"""Replay TTT: 녹화된 데모를 청크 단위로 순서대로 보여 주며 MM-DiT FFN 의 W_down 을 갱신하고,
다음 청크 예측이 갱신 안 한(frozen) 모델보다 나아지는지 본다. 시뮬레이터를 쓰지 않는다.

청크 k (시점 t_k = k * stride, 관측 [o_{t_k-5}, o_{t_k}]) 마다
  1. 평가 (k >= 1): 지금 가중치로 청크 k 를 예측해 정답과 비교한다.
       scene  — forward dynamics 로 o_{t_k+16} 의 DINO latent 샘플 (실행한 행동 조건) / video_gen (행동 없이)
       action — policy 로 a_{t_k:t_k+16} 샘플
       loss   — fd / vg / policy / id 의 flow matching loss (고정 노이즈)
     frozen 과 모든 TTT 설정은 청크마다 같은 노이즈를 쓴다(paired).
  2. 갱신: 청크 k 가 '실행된 뒤' 드러난 정답으로 W_down 을 한 스텝 움직인다 (Q1: 무엇을 정답으로)
       recon — o_{t_k} 재구성 (video_gen, 정답 = 현재 프레임)
       vg    — o_{t_k+16} 예측, 행동 없이 (video_gen)
       fd    — o_{t_k+16} 예측, 실행 행동 조건 (forward_dynamics)
       id    — (o_{t_k}, o_{t_k+16}) 로부터 실행 행동 (inverse_dynamics)
     어느 W_down 을 움직일지 (Q2): image_ff / action_ff / both  x  all / early(0-7) / late(8-15)
  에피소드가 끝나면 W_down 을 원래대로 되돌린다 (episodic).

평가 시점의 가중치는 청크 0..k-1 로만 갱신되었고, 그 마지막 정답 o_{t_{k-1}+16} = o_{t_k} 는
청크 k 의 현재 관측이다. 미래 정보는 새지 않는다.

  python experiments/replay_ttt.py --run smoke --episodes 0:1 --tasks PnPCanToDrawerClose \
      --configs fd:both:all:1e-3 --max-chunks 4
  python experiments/replay_ttt.py --run smoke --verify ...      # upstream forward() 와 수치 비교
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ttt.adapters import lda_dit as L  # noqa: E402
from ttt.envs.view_shift import SHIFTS, apply_shift  # noqa: E402,F401

DATA = REPO / "datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim"
SUFFIX = "_GR1ArmsAndWaistFourierHands_1000"
# 가중치 폴더. 클러스터 잡은 노드 로컬 복사본을 TTT_PRETRAINED 로 넘긴다 (scripts/search_unit.sbatch)
PRETRAINED = Path(__import__("os").environ.get("TTT_PRETRAINED") or REPO / "pretrained")
CKPT = PRETRAINED / "ckpt/LDA-robocasa/checkpoints/LDA-robocasa.pt"

# observation.state / action 44 차원 중 모델이 쓰는 29 차원 (meta/modality.json), 모델 입력 순서대로
KEYS = {"left_arm": (0, 7), "right_arm": (22, 29), "left_hand": (7, 13), "right_hand": (29, 35), "waist": (41, 44)}
EMBODIMENT_ID = 24      # EmbodimentTag.GR1 — simulation_env 의 PolicyWarper 가 넘기는 값
HIST = 5                # FourierGr1ArmsWaist_twohistoryDataConfig.observation_indices = [-5, 0]
H = 16                  # action chunk 길이 = future_observation_indices[0]
LAYERS = {"all": range(16), "early": range(8), "late": range(8, 16)}
# stream=vlm: Qwen-VL 언어 모델 36 블록. inplace = In-Place TTT 의 Qwen3-4B 배치 (zhongweixie 체크포인트와 같다)
VLM_LAYERS = {"all": range(36), "late": range(30, 36), "inplace": (0, 6, 12, 18, 24, 30)}
# stream=vit: Qwen-VL 비전 인코더 24 블록
VIT_LAYERS = {"all": range(24), "early": range(12), "late": range(12, 24)}
QWEN_STREAMS = {"vlm": (VLM_LAYERS, L.qwen_down_projs), "vit": (VIT_LAYERS, L.vit_down_projs)}
TARGETS = {"recon": "video_gen", "vg": "video_gen", "fd": "forward_dynamics", "id": "inverse_dynamics",
           # 메커니즘 확인용 대조
           #   idnc: id 와 같지만 다음 장면 자리에 지금 장면을 넣는다 — 행동의 결과(장면 변화) 정보를 뺀다
           #   pol : 실행한 행동에 policy loss — 다음 장면 없이 "본 화면에서 내가 한 행동을 다시 맞히기"
           "idnc": "inverse_dynamics", "pol": "policy"}


# ------------------------------------------------------------------ 데이터
@dataclass
class Chunk:
    k: int
    t: int
    cond: L.Cond
    z_now: torch.Tensor     # (1, 201, 384) o_t
    z_next: torch.Tensor    # (1, 201, 384) o_{t+16}
    act: torch.Tensor       # (1, 16, 138) 정규화된 실행 행동
    mask: torch.Tensor      # (1, 16, 138)
    meta: dict              # 결과 행에 그대로 붙는 청크 정보 (rollout: after_success)


def list_tasks() -> list[str]:
    return sorted(p.name[len("gr1_unified."):-len(SUFFIX)] for p in DATA.glob(f"gr1_unified.*{SUFFIX}"))


def pick_episodes(task: str, sl: str, n_total: int = 1000) -> list[int]:
    """태스크마다 고정된 순열에서 sl("a:b") 구간을 고른다. dev / test 를 겹치지 않게 나누는 용도."""
    a, b = (int(x) for x in sl.split(":"))
    perm = np.random.default_rng(zlib.crc32(task.encode())).permutation(n_total)
    return [int(e) for e in perm[a:b]]


def _resize(raw: np.ndarray) -> np.ndarray:
    """평가 때와 같은 전처리 (model2robocasa_interface_with_history._resize_image)."""
    return np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA) for f in raw])


def _sincos(s29: np.ndarray) -> np.ndarray:
    """(..., 29) -> (..., 58): 키별 [sin, cos] (StateActionSinCosTransform / PolicyWarper.normalize_state)."""
    out, i = [], 0
    for a, b in KEYS.values():
        x = s29[..., i:i + b - a]
        out += [np.sin(x), np.cos(x)]
        i += b - a
    return np.concatenate(out, -1).astype(np.float32)


def _norm_actions(a29: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    """(..., 29) -> 정규화 행동, 마스크. min_max -> [-1, 1], min == max 인 차원은 0 (Normalizer.forward).
    마스크는 키별로 그 행이 전부 0 이 아니면 유효 (pad_action_state_with_key)."""
    mn, mx = np.asarray(stats["min"]), np.asarray(stats["max"])
    ok = mn != mx
    a_norm = np.zeros(a29.shape, dtype=np.float32)
    a_norm[..., ok] = 2 * (a29[..., ok] - mn[ok]) / (mx[ok] - mn[ok]) - 1
    masks, i = [], 0
    for a, b in KEYS.values():
        valid = (a_norm[..., i:i + b - a] != 0).any(-1, keepdims=True)
        masks.append(np.repeat(valid, b - a, -1))
        i += b - a
    return a_norm, np.concatenate(masks, -1).astype(np.float32)


def heldout_selection() -> dict:
    """scripts/download_heldout_gr1.py 가 고른, 학습에 안 쓰인 전문가 데모 (gr1_arms_waist.*)."""
    return json.loads((DATA / "heldout_selection.json").read_text())


def load_episode(task: str, ep: int, stats: dict, shift: str = "none", heldout: bool = False):
    import decord

    d = DATA / (heldout_selection()[task]["dir"] if heldout else f"gr1_unified.{task}{SUFFIX}")
    c = ep // json.loads((d / "meta/info.json").read_text())["chunks_size"]
    df = pd.read_parquet(d / f"data/chunk-{c:03d}/episode_{ep:06d}.parquet")
    tasks = {}
    for line in open(d / "meta/tasks.jsonl"):
        r = json.loads(line)
        tasks[r["task_index"]] = r["task"]
    lang = tasks[int(df["annotation.human.coarse_action"].iloc[0])]

    vr = decord.VideoReader(str(d / f"videos/chunk-{c:03d}/observation.images.ego_view/episode_{ep:06d}.mp4"))
    T = min(len(df), len(vr))
    frames = _resize(apply_shift(vr.get_batch(list(range(T))).asnumpy(), shift))
    state = np.stack(df["observation.state"].values)[:T]
    action = np.stack(df["action"].values)[:T]
    s58 = _sincos(np.concatenate([state[:, a:b] for a, b in KEYS.values()], 1))
    a_norm, m29 = _norm_actions(np.concatenate([action[:, a:b] for a, b in KEYS.values()], 1), stats)
    return frames, s58, a_norm, m29, lang


def demo_steps(task: str, ep: int, stats: dict, stride: int, shift: str, heldout: bool = False):
    """데모 하나 -> (프레임, 청크별 step, 언어, 에피소드 정보). step 의 hist / curr / next 는 프레임 인덱스."""
    frames, s58, a_norm, m29, lang = load_episode(task, ep, stats, shift, heldout)
    steps = []
    for t in range(0, len(frames) - H, stride):
        h = max(t - HIST, 0)   # 에피소드 앞쪽은 첫 프레임으로 채운다 (padding_strategy="first_last")
        steps.append(dict(t=t, hist=h, curr=t, next=t + H, state=s58[[h, t]], act=a_norm[t:t + H], mask=m29[t:t + H]))
    return frames, steps, lang, {"T": len(frames)}


def rollout_steps(path: Path, stats: dict, shift: str):
    """experiments/collect_rollouts.py 의 기록 하나. 청크 k 의 정답 프레임은 다음 쿼리의 현재 프레임이다.

    실행 행동은 정책 자신이 낸 것이다(정답이 아니다). 그래서 이 소스에서 act_* 지표는 '오차' 가 아니라
    'frozen 이 실제로 실행한 행동과의 차이' 다.
    """
    d = np.load(path)
    K = len(d["action"])
    frames = _resize(apply_shift(np.concatenate([d["hist"], d["curr"]]), shift))   # [hist 0..K-1, curr 0..K]
    s58 = _sincos(d["state"])
    a_norm, m29 = _norm_actions(d["action"], stats)
    reached = np.cumsum(d["success"]) > 0
    steps = [dict(t=H * k, hist=k, curr=K + k, next=K + k + 1, state=s58[k], act=a_norm[k], mask=m29[k],
                  after_success=bool(k > 0 and reached[k - 1]))
             for k in range(K) if d["n_exec"][k] == H]   # done 으로 중간에 끊긴 청크는 정답 위치가 다르다
    return frames, steps, str(d["lang"]), {"T": K * H, "success": bool(d["success"].any())}


def build_chunks(model, frames, steps, lang, max_chunks, action_dim):
    steps = steps[:max_chunks]
    need = sorted({s[x] for s in steps for x in ("hist", "curr", "next")})
    z = dict(zip(need, L.encode_frames(model, frames[need])))
    dev = model.action_model.device

    def pad(x):
        out = np.zeros((H, action_dim), dtype=np.float32)
        out[:, :x.shape[1]] = x
        return torch.from_numpy(out)[None].to(dev)

    chunks = []
    for k, s in enumerate(steps):
        h = [s["hist"], s["curr"]]
        cond = L.encode_cond(model, [frames[i] for i in h], torch.stack([z[i] for i in h]), lang, s["state"], EMBODIMENT_ID)
        meta = {"after_success": s["after_success"]} if "after_success" in s else {}
        chunks.append(Chunk(k, s["t"], cond, z[s["curr"]][None], z[s["next"]][None], pad(s["act"]), pad(s["mask"]), meta))
    return chunks


# ------------------------------------------------------------------ 평가
def draw_t(head, n, gen):
    """upstream sample_time 과 같은 분포. Beta(a, 1) 의 역CDF 가 u^(1/a) 라서 generator 를 쓸 수 있다.

    u 를 [i/n, (i+1)/n) 에서 하나씩 뽑는 층화 추출이다. 분포는 그대로이고 n 개 평균의 분산만 준다
    (청크 하나의 TTT gradient 가 t 추출 잡음에 묻히지 않도록).
    """
    cfg = head.config
    assert cfg.noise_beta_beta == 1.0
    u = (torch.arange(n, device=gen.device) + torch.rand(n, generator=gen, device=gen.device)) / n
    return (cfg.noise_s - u ** (1.0 / cfg.noise_beta_alpha)) / cfg.noise_s


def seed_of(*xs) -> int:
    return zlib.crc32("|".join(map(str, xs)).encode())


@torch.no_grad()
def evaluate(model, ch: Chunk, seed: int, n_samples: int, n_draws: int, record: list | None = None) -> dict:
    """record 를 주면 샘플한 예측(장면: fd 첫 샘플, 행동: 샘플 평균)을 거기에 덧붙인다 (그림용)."""
    head, dev = model.action_model, model.action_model.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = {}

    noise = torch.randn((n_samples, *ch.z_next.shape[1:]), generator=gen, device=dev)
    for task, tag in (("forward_dynamics", "fd"), ("video_gen", "vg")):
        zp = L.sample(model, ch.cond, task, noise, actions=ch.act)
        if tag == "fd":
            z_fd = zp[0]
        out[f"{tag}_mse"] = F.mse_loss(zp, ch.z_next.expand_as(zp)).item()
        out[f"{tag}_cos"] = F.cosine_similarity(zp, ch.z_next.expand_as(zp), dim=-1).mean().item()

    an = torch.randn((n_samples, *ch.act.shape[1:]), generator=gen, device=dev)
    ap = L.sample(model, ch.cond, "policy", an).clamp(-1, 1)   # 실행 전 unnormalize_actions 가 clip 한다
    m = ch.mask.expand_as(ap)
    out["act_mse"] = (((ap - ch.act) ** 2 * m).sum() / m.sum()).item()
    out["act_l1"] = (((ap - ch.act).abs() * m).sum() / m.sum()).item()
    if record is not None:
        record.append({"k": ch.k, "z_fd": z_fd.cpu(), "act": ap.mean(0).cpu()})

    t = draw_t(head, n_draws, gen)
    on = torch.randn((n_draws, *ch.z_next.shape[1:]), generator=gen, device=dev)
    acn = torch.randn((n_draws, *ch.act.shape[1:]), generator=gen, device=dev)
    kw = dict(obs_target=ch.z_next, actions=ch.act, action_mask=ch.mask)
    out["fd_loss"] = L.flow_loss(model, ch.cond, "forward_dynamics", t, on, **kw).mean().item()
    out["vg_loss"] = L.flow_loss(model, ch.cond, "video_gen", t, on, **kw).mean().item()
    out["pol_loss"] = L.flow_loss(model, ch.cond, "policy", t, acn, **kw).mean().item()
    out["id_loss"] = L.flow_loss(model, ch.cond, "inverse_dynamics", t, acn, **kw).mean().item()
    return out


# ------------------------------------------------------------------ TTT
@dataclass
class Cfg:
    target: str
    stream: str
    layers: str
    lr: float
    opt: str = "nsgd"

    @classmethod
    def parse(cls, s: str) -> "Cfg":
        """target:stream:layers:lr[:opt]  예) fd:both:all:1e-4, fd:image:late:20:sgd, fd:vlm:late:1e-4"""
        target, stream, layers, lr, *opt = s.split(":")
        assert target in TARGETS and layers in (QWEN_STREAMS[stream][0] if stream in QWEN_STREAMS else LAYERS), s
        assert stream in L.STREAMS or stream in QWEN_STREAMS, s
        assert not opt or opt[0] in ("nsgd", "sgd"), s
        return cls(target, stream, layers, float(lr), *opt)

    @property
    def name(self) -> str:
        base = f"{self.target}:{self.stream}:{self.layers}:{self.lr:g}"
        return base if self.opt == "nsgd" else f"{base}:{self.opt}"


def ttt_step(model, ch: Chunk, cfg: Cfg, params, w_norm, gen, n_draws) -> tuple[float, float]:
    """청크 ch 의 정답으로 W_down 을 한 스텝. 반환: (갱신 전 loss, ‖grad‖).

    stream=vlm 이면 Qwen-VL 을 gradient 가 흐르게 다시 돌려 ch.cond.vl 을 바꿔 끼운다.
    """
    head = model.action_model
    t = draw_t(head, n_draws, gen)
    if TARGETS[cfg.target] in ("inverse_dynamics", "policy"):
        noise = torch.randn((n_draws, *ch.act.shape[1:]), generator=gen, device=gen.device)
    else:
        noise = torch.randn((n_draws, *ch.z_next.shape[1:]), generator=gen, device=gen.device)
    target = ch.z_now if cfg.target in ("recon", "idnc") else ch.z_next
    cond = dataclasses.replace(ch.cond, vl=L.vlm_hidden(model, ch.cond.vlm_inputs)) if cfg.stream in QWEN_STREAMS else ch.cond
    loss = L.flow_loss(model, cond, TARGETS[cfg.target], t, noise,
                       obs_target=target, actions=ch.act, action_mask=ch.mask).mean()
    # 마지막 블록의 action_ff 는 image 출력에 닿지 않는다(그 반대도). 그런 텐서는 grad 0.
    grads = torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True)
    g_norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads)).item()
    # nsgd: 한 스텝의 크기를 ‖W_down‖ 대비 lr 로 고정한다. 정답마다 loss 스케일이 달라서
    # (행동 vs DINO latent) 같은 lr 의 SGD 로는 Q1 비교가 공정하지 않다.
    # sgd : 스텝이 gradient 에 비례 — 이미 잘 맞히는 청크에서는 덜 움직인다.
    scale = cfg.lr * w_norm / (g_norm + 1e-12) if cfg.opt == "nsgd" else cfg.lr
    with torch.no_grad():
        for p, g in zip(params, grads):
            p.sub_(scale * g)
    return loss.item(), g_norm


def run_config(model, chunks, cfg: Cfg, args, ep_key) -> list[dict]:
    vlm = cfg.stream in QWEN_STREAMS
    if vlm:
        # Qwen-VL 은 bf16 이다. 상대 1e-4 갱신이 반올림으로 사라지지 않게 고르는 down projection 만 fp32 로 올린다.
        # autocast 가 연산 때 다시 bf16 으로 내리므로 갱신 전 출력은 frozen 과 같다.
        layer_sets, select = QWEN_STREAMS[cfg.stream]
        mods = select(model, layer_sets[cfg.layers])
        for m in mods:
            m.float()
        params = [m.weight for m in mods]
    else:
        params = L.ffn_down_weights(model, cfg.stream, LAYERS[cfg.layers])
    saved = [p.detach().clone() for p in params]
    w_norm = torch.sqrt(sum((p.float() ** 2).sum() for p in params)).item()
    for p in params:
        p.requires_grad_(True)
    gen = torch.Generator(device=model.action_model.device).manual_seed(seed_of(*ep_key, cfg.name, "upd"))
    rows = []
    try:
        for ch in chunks:
            row = {"cfg": cfg.name, "k": ch.k, "t": ch.t, **ch.meta}
            if ch.k >= 1:
                ev = ch
                if vlm:   # 지금까지 갱신된 Qwen-VL 로 이 청크의 특징을 다시 만든다
                    with torch.no_grad():
                        ev = dataclasses.replace(ch, cond=dataclasses.replace(ch.cond, vl=L.vlm_hidden(model, ch.cond.vlm_inputs)))
                row.update(evaluate(model, ev, seed_of(*ep_key, ch.k), args.samples, args.draws,
                                    record=getattr(args, "record", None)))
            if ch.k < len(chunks) - 1:   # 마지막 청크의 갱신은 쓰일 곳이 없다
                for _ in range(args.inner_steps):
                    row["upd_loss"], row["gnorm"] = ttt_step(model, ch, cfg, params, w_norm, gen,
                                                             args.update_draws)
                if not np.isfinite(row["upd_loss"]):
                    raise FloatingPointError(f"{cfg.name}: non-finite loss at k={ch.k}")
            if ch.k >= 1:
                rows.append(row)
        drift = torch.sqrt(sum(((p - s) ** 2).sum() for p, s in zip(params, saved))).item()
        for r in rows:
            r["drift"] = drift / w_norm
    finally:
        with torch.no_grad():   # episodic: 에피소드마다 원래 W_down 으로
            for p, s in zip(params, saved):
                p.copy_(s)
                p.requires_grad_(False)
            if vlm:
                for m in mods:
                    m.to(torch.bfloat16)
    return rows


# ------------------------------------------------------------------ upstream 과의 일치 확인
def verify(model, ch: Chunk, frames_hist, frame_next):
    """MMDiT_ActionHeader.forward / predict_action 과 lda_dit 을 같은 노이즈로 비교한다."""
    head, dev = model.action_model, model.action_model.device
    c = ch.cond
    B = 4
    tasks = ["policy", "inverse_dynamics", "forward_dynamics", "video_gen"]
    bf = torch.bfloat16
    curr = torch.from_numpy(np.stack(frames_hist).transpose(0, 3, 1, 2))[None].repeat(B, 1, 1, 1, 1).to(dev, bf)
    fut = torch.from_numpy(frame_next.transpose(2, 0, 1))[None, None].repeat(B, 1, 1, 1, 1).to(dev, bf)
    kw = dict(vl_embs=c.vl.repeat(B, 1, 1), actions=ch.act.repeat(B, 1, 1).to(bf),
              action_mask=ch.mask.repeat(B, 1, 1).to(bf), state=c.state.repeat(B, 1, 1).to(bf),
              future_imgs=fut, curr_imgs=curr, embodiment_id=c.emb_id.repeat(B),
              assigned_tasks=tasks, encoder_attention_mask=c.vl_mask.repeat(B, 1))
    torch.manual_seed(123)
    with torch.no_grad(), torch.autocast("cuda", dtype=bf):
        up = head(**kw)["loss"].item()

    # upstream 의 난수 소비 순서를 그대로 재현: action t, action noise, obs t, obs noise
    torch.manual_seed(123)
    act_t = head.sample_time(2, device=dev, dtype=bf).reshape(-1)
    act_noise = torch.randn((2, *ch.act.shape[1:]), dtype=bf, device=dev)
    obs_t = head.sample_time(2, device=dev, dtype=bf).reshape(-1)
    obs_noise = torch.randn((2, *ch.z_next.shape[1:]), dtype=bf, device=dev)
    lk = dict(obs_target=ch.z_next, actions=ch.act, action_mask=ch.mask)
    with torch.no_grad():
        pol = L.flow_loss(model, c, "policy", act_t[:1], act_noise[:1], **lk).item()
        idl = L.flow_loss(model, c, "inverse_dynamics", act_t[1:], act_noise[1:], **lk).item()
        fd = L.flow_loss(model, c, "forward_dynamics", obs_t[:1], obs_noise[:1], **lk).item()
        vg = L.flow_loss(model, c, "video_gen", obs_t[1:], obs_noise[1:], **lk).item()
    mine = pol + idl + (fd + vg) / 2
    print(f"[verify] forward loss  upstream={up:.6f}  lda_dit={mine:.6f}  "
          f"(policy {pol:.4f}, id {idl:.4f}, fd {fd:.4f}, vg {vg:.4f})  rel.diff={abs(up - mine) / up:.2e}")

    torch.manual_seed(7)
    with torch.no_grad(), torch.autocast("cuda", dtype=bf):
        a_up = head.predict_action(c.vl, c.state.to(bf), None, curr[:1], c.emb_id, c.vl_mask).float()
    torch.manual_seed(7)
    n0 = torch.randn((1, *ch.act.shape[1:]), dtype=bf, device=dev).float()
    a_mine = L.sample(model, c, "policy", n0)
    m = ch.mask
    err = lambda a: (((a.clamp(-1, 1) - ch.act) ** 2 * m).sum() / m.sum()).item()  # noqa: E731
    print(f"[verify] predict_action  max|diff|={((a_up - a_mine) * m).abs().max().item():.4f}  "
          f"action mse vs demo: upstream={err(a_up):.4f}  lda_dit={err(a_mine):.4f}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/replay_ttt/<run>/")
    ap.add_argument("--tasks", default="all", help="쉼표 목록 또는 all")
    ap.add_argument("--episodes", default="0:1",
                    help="데모: 태스크별 고정 순열의 구간 a:b / rollout: 에피소드 번호(= reset seed) 구간 a:b")
    ap.add_argument("--rollouts", type=Path, help="데모 대신 재생할 collect_rollouts.py 기록 폴더")
    ap.add_argument("--heldout", action="store_true",
                    help="학습 데모 대신 학습에 안 쓰인 전문가 데모 (heldout_selection.json 의 순서로 --episodes 구간)")
    ap.add_argument("--configs", nargs="*", default=[], help="target:stream:layers:lr")
    ap.add_argument("--stride", type=int, default=H)
    ap.add_argument("--max-chunks", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=4, help="평가 샘플링 노이즈 개수")
    ap.add_argument("--draws", type=int, default=8, help="평가 FM loss 의 (t, noise) 개수")
    ap.add_argument("--update-draws", type=int, default=16, help="갱신 loss 의 (t, noise) 개수")
    ap.add_argument("--inner-steps", type=int, default=1)
    ap.add_argument("--shift", choices=SHIFTS, default="none")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    out_dir = REPO / "results/replay_ttt" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.shard == 0:
        (out_dir / "meta.json").write_text(json.dumps(vars(args), indent=2, default=str))
    cfgs = list({c.name: c for c in map(Cfg.parse, args.configs)}.values())   # 중복 제거, 순서 유지

    if args.rollouts:
        a, b = (int(x) for x in args.episodes.split(":"))
        tasks = sorted(p.name for p in args.rollouts.iterdir() if p.is_dir()) if args.tasks == "all" else args.tasks.split(",")
        jobs = [(t, e) for t in tasks for e in range(a, b) if (args.rollouts / t / f"ep{e:03d}.npz").exists()]
    elif args.heldout:
        a, b = (int(x) for x in args.episodes.split(":"))
        sel = heldout_selection()
        tasks = sorted(sel) if args.tasks == "all" else args.tasks.split(",")
        jobs = [(t, e) for t in tasks for e in sel[t]["episodes"][a:b]]
    else:
        tasks = list_tasks() if args.tasks == "all" else args.tasks.split(",")
        jobs = [(t, e) for t in tasks for e in pick_episodes(t, args.episodes)]
    jobs = jobs[args.shard::args.num_shards]
    print(f"[shard {args.shard}/{args.num_shards}] {len(jobs)} episodes x {len(cfgs)} configs", flush=True)

    t0 = time.time()
    model = L.load_model(str(CKPT), str(PRETRAINED), f"/tmp/lda_ckpt_view_replay_{args.shard}")
    stats = model.norm_stats["gr1"]["action"]
    action_dim = int(model.config.framework.action_model.action_dim)
    print(f"model loaded {time.time() - t0:.0f}s", flush=True)

    out = open(out_dir / f"shard{args.shard}.jsonl", "a")
    done = set()
    for line in open(out_dir / f"shard{args.shard}.jsonl"):
        r = json.loads(line)
        done.add((r["task"], r["ep"], r["cfg"]))

    for task, ep in jobs:
        todo = [c for c in ["frozen"] + [c.name for c in cfgs] if (task, ep, c) not in done]
        if not todo and not args.verify:
            continue
        te = time.time()
        if args.rollouts:
            frames, steps, lang, ep_info = rollout_steps(args.rollouts / task / f"ep{ep:03d}.npz", stats, args.shift)
        else:
            frames, steps, lang, ep_info = demo_steps(task, ep, stats, args.stride, args.shift, args.heldout)
        chunks = build_chunks(model, frames, steps, lang, args.max_chunks, action_dim)
        ep_key = (task, ep)
        info = {"task": task, "ep": ep, **ep_info}
        print(f"{task} ep{ep}: {ep_info}, {len(chunks)} chunks, cache {time.time() - te:.0f}s  [{lang}]", flush=True)

        if args.verify:
            ch = chunks[1]
            s = steps[1]
            verify(model, ch, [frames[s["hist"]], frames[s["curr"]]], frames[s["next"]])
            return

        if "frozen" in todo:
            ts = time.time()
            rows = []
            for ch in chunks[1:]:
                row = {**info, "cfg": "frozen", "k": ch.k, "t": ch.t, **ch.meta,
                       **evaluate(model, ch, seed_of(*ep_key, ch.k), args.samples, args.draws)}
                # 바뀌지 않는다고 예측하는 기준선: o_{t+16} 대신 o_t
                row["copy_mse"] = F.mse_loss(ch.z_now, ch.z_next).item()
                row["copy_cos"] = F.cosine_similarity(ch.z_now, ch.z_next, dim=-1).mean().item()
                rows.append(row)
            out.writelines(json.dumps(r) + "\n" for r in rows)
            out.flush()
            print(f"  frozen {time.time() - ts:.0f}s", flush=True)

        for cfg in cfgs:
            if cfg.name not in todo:
                continue
            ts = time.time()
            try:
                rows = run_config(model, chunks, cfg, args, ep_key)
            except FloatingPointError as e:
                print(f"  {cfg.name}: {e}", flush=True)
                rows = [{"cfg": cfg.name, "k": -1, "diverged": True}]
            for r in rows:
                out.write(json.dumps({**info, **r}) + "\n")
            out.flush()
            print(f"  {cfg.name} {time.time() - ts:.0f}s", flush=True)
        del chunks
        torch.cuda.empty_cache()
    print(f"[shard {args.shard}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
