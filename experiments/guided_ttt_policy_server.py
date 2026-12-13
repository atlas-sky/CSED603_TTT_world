"""Instruction-guided layer selection 정책 서버 (interim report §5.2, closed-loop).

experiments/ttt_policy_server.py (§5.1, 박지환) 와 같은 websocket 정책 서버 · 같은 수치 경로(lda_dit) ·
같은 에피소드 짝짓기(episode_key) 를 쓰고, 갱신 단계만 바꾼다. 쿼리 k (직전 청크가 실행된 직후) 마다:

  1. 지시문에서 대상 물체와 목적지를 뽑고 (ttt.grounding.parse_targets), frozen Grounding DINO 로
     지금 관측 o_{t+K} 에서 박스를 찾아 DINOv3 토큰 영역으로 바꾼다.
  2. 영역마다 토큰을 update / evaluation 으로 나눈다. evaluation 토큰은 갱신 loss 에서 뺀다.
     영역이나 evaluation 토큰이 모자라면 이 청크는 갱신하지 않는다.
  3. 갱신 gradient: evaluation 토큰을 뺀 균일 world loss (Eq. 2, 기본 fd = 실행한 행동 조건 미래 DINO 예측)
     를 Qwen-VL ViT 24 블록 MLP linear_fc2 전부에 대해 한 번 역전파한다. 후보 G 는 모두 같은 W_t 에서의
     한 스텝이라 G 의 gradient 는 이 한 번의 역전파에서 그 블록 부분을 떼면 된다.
  4. 후보 G (파라미터 수가 같은 연속 블록 묶음) 마다 G 만 한 스텝 움직인 뒤, 같은 청크 입력 · 같은 (t, noise) 로
     L_rel (Eq. 4, 영역별 평균한 evaluation 토큰 world loss) 을 다시 재서 S(G) = L_rel(W_t) - L_rel(W_t^G) (Eq. 5).
  5. S 가 가장 큰 양수인 G 의 갱신만 남긴다. 양수가 없으면 갱신 전 가중치 그대로.
  6. (지금 가중치로) 다음 16 개 행동을 샘플한다.

비교군 (보고서 §5.2 Evaluation Protocol) 은 같은 서버의 옵션이다:
  --select none                                    frozen (같은 수치 경로)
  --select fixed:<g> --tokens none                 fixed-layer WA-TTT (g 는 dev 에피소드에서 고른다)
  --select random    --tokens none                 random-layer WA-TTT
  --select guided    --tokens instruction          제안 방법
  --select guided    --tokens uniform              evaluation 토큰을 patch 전체에서 고르게 (지시문 정보 없음)
  --select guided    --tokens distractor           grounding 에 지시문과 무관한 다른 보이는 물체
  --select fixed:<g> --tokens instruction --gate   고정 묶음 + 같은 수락 규칙 (선택 없이 gate 만의 효과)
  --select all       --tokens none                 ViT 전 블록 (§5.1 과 같은 위치, 갱신 정답만 world loss)

  python experiments/guided_ttt_policy_server.py --port 5900 --select guided --tokens instruction \
      --log results/x/server.jsonl [--debug-dir results/x/debug]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments"), str(REPO / "third_party" / "LDA-1B")]
import replay_ttt as R  # noqa: E402
from ttt_policy_server import TTTPolicy  # noqa: E402

from ttt import grounding as G  # noqa: E402
from ttt import plan as PL  # noqa: E402
from ttt.adapters import lda_dit as L  # noqa: E402

logger = logging.getLogger("guided_ttt_policy_server")
N_VIT = 24
TASK = {"fd": "forward_dynamics", "vg": "video_gen", "id": "inverse_dynamics"}


def token_obs_loss(model, c: L.Cond, task: str, t, noise, obs_target, actions=None) -> torch.Tensor:
    """lda_dit.flow_loss 의 관측 분기와 같은 식인데 토큰별로 돌려준다: (R, 201).
    flow_loss(...) == token_obs_loss(...).mean(-1) 이다 (test: --self-test)."""
    head = model.action_model
    Rn = t.shape[0]
    emb = c.emb_id.expand(Rn)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t_disc = (t * head.num_timestep_buckets).long()
        x1 = obs_target.expand(Rn, -1, -1)
        tt = t[:, None, None]
        noisy = (1 - tt) * noise + tt * x1
        vel = x1 - noise
        if task == "forward_dynamics":
            act_feat = L._clean_action_feat(head, actions, Rn, emb)
        else:
            act_feat = head.action_learnable_tokens.weight.unsqueeze(0).expand(Rn, -1, -1)
        img_tok, _ = L._dit(head, c, noisy, act_feat, t_disc, task)
        pred = head.obs_projector(img_tok)[:, -(head.obs_len + head.glob_len):]
    return ((pred.float() - vel.float()) ** 2).mean(-1)


def l_rel(tok_loss: torch.Tensor, eval_sets) -> float:
    """Eq. 4: 영역별로 evaluation 토큰 평균을 낸 뒤 영역 평균 (큰 박스가 지배하지 않게). tok_loss: (R, 201)."""
    per_tok = tok_loss.mean(0)
    return float(torch.stack([per_tok[torch.as_tensor(v, device=per_tok.device)].mean() for v in eval_sets]).mean())


class GuidedTTTPolicy(TTTPolicy):
    def __init__(self, model, args, log_path: Path | None):
        super().__init__(model, None, args.update_draws, log_path)   # cfg=None: 부모는 파라미터를 고르지 않는다
        self.args = args
        mods = L.vit_down_projs(model, range(N_VIT))
        for m in mods:
            m.float()   # bf16 에서는 상대 1e-4 갱신이 반올림으로 사라진다. 모든 조건(frozen 포함)에 똑같이 올린다
        self.params = [m.weight for m in mods]
        self.saved = [p.detach().clone() for p in self.params]
        self.w_norm = torch.sqrt(sum((p ** 2).sum() for p in self.params)).item()
        n = args.n_groups
        assert N_VIT % n == 0, "묶음마다 파라미터 수가 같도록 24 를 나누는 수"
        self.groups = [list(range(i * N_VIT // n, (i + 1) * N_VIT // n)) for i in range(n)]
        self.g_norm_w = [torch.sqrt(sum((self.params[i] ** 2).sum() for i in g)).item() for g in self.groups]
        self.active = args.select != "none"
        for p in self.params:
            p.requires_grad_(self.active)
        sel = args.select
        self.fixed = int(sel.split(":")[1]) if sel.startswith("fixed:") else None
        self.gate = args.gate if args.gate is not None else sel == "guided"
        if sel == "guided" or self.gate:
            assert args.tokens != "none", "후보 점수(L_rel)에는 evaluation 토큰이 필요하다"
        self.grounder = None
        if self.active and args.tokens != "none":
            self.grounder = G.Grounder(args.grounding, box_threshold=args.box_threshold,
                                       text_threshold=args.text_threshold)
        self.phrases: list[str] = []
        self.np_rng = np.random.default_rng(0)   # 첫 쿼리에 episode_start 가 없을 때를 위한 기본값
        if args.debug_dir:
            args.debug_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 에피소드
    def _reset(self, key: str):
        super()._reset(key)
        self.np_rng = np.random.default_rng(zlib.crc32(f"{key}|split".encode()))
        self.phrases = []

    def _seed(self, *xs) -> int:
        return zlib.crc32("|".join(map(str, (self.key, self.k) + xs)).encode())

    # ------------------------------------------------------------------ 토큰 나누기
    def _split(self, img: np.ndarray, lang: str, row: dict) -> G.TokenSplit | None:
        mode = self.args.tokens
        if mode == "none":
            return None
        if not self.phrases:
            self.phrases = G.parse_targets(lang)
        row["phrases"] = self.phrases
        t0 = time.time()
        boxes = self.grounder.detect(img, self.phrases)
        if mode == "distractor":
            boxes = self.grounder.distractors(img, boxes, n=max(len(self.phrases), 1))
        split = G.split_tokens(boxes, self.np_rng, self.args.eval_frac, self.args.min_eval)
        if mode == "uniform" and split.skipped is None:   # 개수와 건너뛰는 청크는 지시문 조건과 맞춘다
            split = G.uniform_split(split.n_eval, self.np_rng)
        row["t_ground"] = round(time.time() - t0, 3)
        row["boxes"] = [[b.phrase, round(b.score, 3), [round(v, 1) for v in b.xyxy]] for b in boxes]
        row["n_eval"] = split.n_eval
        return split

    # ------------------------------------------------------------------ loss
    def _update_loss(self, cond, ch, update_mask: np.ndarray | None) -> torch.Tensor:
        a = self.args
        tt = R.draw_t(self.model.action_model, a.update_draws, self.gen_upd)
        if a.target == "id":
            noise = torch.randn((a.update_draws, *ch["act"].shape[1:]), generator=self.gen_upd, device=self.dev)
            return L.flow_loss(self.model, cond, TASK["id"], tt, noise, obs_target=ch["z_next"],
                               actions=ch["act"], action_mask=ch["mask"]).mean()
        noise = torch.randn((a.update_draws, *ch["z_next"].shape[1:]), generator=self.gen_upd, device=self.dev)
        tok = token_obs_loss(self.model, cond, TASK[a.target], tt, noise, ch["z_next"], ch["act"])
        if update_mask is None:
            return tok.mean()
        m = torch.as_tensor(update_mask, device=self.dev, dtype=tok.dtype)
        return (tok * m).sum() / (m.sum() * tok.shape[0])

    @torch.no_grad()
    def _l_rel(self, ch, split: G.TokenSplit, recompute_vl: bool) -> float:
        a = self.args
        gen = torch.Generator(device=self.dev).manual_seed(self._seed("score"))   # 모든 후보가 같은 (t, noise)
        tt = R.draw_t(self.model.action_model, a.score_draws, gen)
        noise = torch.randn((a.score_draws, *ch["z_next"].shape[1:]), generator=gen, device=self.dev)
        cond = ch["cond"]
        if recompute_vl:
            cond = dataclasses.replace(cond, vl=L.vlm_hidden(self.model, cond.vlm_inputs))
        tok = token_obs_loss(self.model, cond, TASK[a.score_task], tt, noise, ch["z_next"], ch["act"])
        return l_rel(tok, split.eval_sets)

    # ------------------------------------------------------------------ 한 스텝
    def _step(self, idx: list[int], grads, sign: float = 1.0, scales: dict | None = None):
        with torch.no_grad():
            for i in idx:
                self.params[i].sub_(sign * scales[i] * grads[i])

    def _scales(self, grads, gi: int | None) -> dict:
        """nsgd (replay_ttt.ttt_step 과 같은 규칙): 묶음마다 ‖ΔW_G‖ = lr · ‖W_G‖."""
        idx = list(range(N_VIT)) if gi is None else self.groups[gi]
        w = self.w_norm if gi is None else self.g_norm_w[gi]
        gn = torch.sqrt(sum((grads[i] ** 2).sum() for i in idx)).item()
        return {i: self.args.lr * w / (gn + 1e-12) for i in idx}

    def _update(self, ch: dict, img: np.ndarray, lang: str, row: dict):
        split = self._split(img, lang, row)
        if split is not None and split.skipped:
            row["skipped"] = split.skipped
            return split
        t0 = time.time()
        cond = dataclasses.replace(ch["cond"], vl=L.vlm_hidden(self.model, ch["cond"].vlm_inputs))   # grad 경로
        loss = self._update_loss(cond, ch, None if split is None else split.update_mask)
        grads = torch.autograd.grad(loss, self.params, allow_unused=True, materialize_grads=True)
        del cond
        row["upd_loss"] = round(loss.item(), 6)
        row["t_grad"] = round(time.time() - t0, 3)
        if not np.isfinite(row["upd_loss"]):
            row["skipped"] = "nonfinite"
            return split

        sel = self.args.select
        if sel == "guided":
            cands = list(range(len(self.groups)))
        elif sel == "random":
            cands = [int(self.np_rng.integers(len(self.groups)))]
        elif sel == "all":
            cands = [None]
        else:
            cands = [self.fixed]

        t0 = time.time()
        if not self.gate:
            gi = cands[0]
            sc = self._scales(grads, gi)
            self._step(list(sc), grads, scales=sc)
            row["chosen"] = "all" if gi is None else gi
        else:
            base = self._l_rel(ch, split, recompute_vl=False)   # ch.cond.vl 은 지금 가중치로 만든 것이다
            scores = {}
            for gi in cands:
                sc = self._scales(grads, gi)
                self._step(list(sc), grads, scales=sc)
                scores[gi] = base - self._l_rel(ch, split, recompute_vl=True)
                self._step(list(sc), grads, sign=-1.0, scales=sc)   # 되돌린다 (다른 후보는 W_t 에서 평가)
            best = max(scores, key=scores.get)
            row["l_rel"] = round(base, 6)
            row["scores"] = {str("all" if g is None else g): round(s, 7) for g, s in scores.items()}
            if scores[best] > 0:
                sc = self._scales(grads, best)
                self._step(list(sc), grads, scales=sc)
                row["chosen"] = "all" if best is None else best
            else:
                row["chosen"] = None
                row["skipped"] = "no_positive"
        row["t_cand"] = round(time.time() - t0, 3)
        return split

    # ------------------------------------------------------------------ 디버그 그림
    def _debug(self, img: np.ndarray, split: G.TokenSplit | None, row: dict):
        import cv2

        a = self.args
        if not a.debug_dir or self.k % a.debug_every:
            return
        vis = cv2.resize(img, (448, 448), interpolation=cv2.INTER_NEAREST).copy()
        f = 448 / 224
        if split is not None:
            s = 224 / G.GRID * f
            for v in split.eval_sets:
                for tok in v:
                    r, q = divmod(int(tok) - G.N_GLOBAL, G.GRID)
                    cv2.rectangle(vis, (int(q * s), int(r * s)), (int((q + 1) * s), int((r + 1) * s)), (255, 0, 255), 1)
            for b in split.regions:
                x0, y0, x1, y1 = (int(v * f) for v in b.xyxy)
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(vis, f"{b.phrase} {b.score:.2f}", (x0, max(y0 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 255, 0), 1)
        cv2.putText(vis, f"k={self.k} chosen={row.get('chosen')} {row.get('skipped') or ''}", (4, 440),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        name = "".join(ch if ch.isalnum() else "_" for ch in self.key)[:80]
        cv2.imwrite(str(a.debug_dir / f"{name}_k{self.k:03d}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    # ------------------------------------------------------------------ 정책
    def predict_action(self, examples, episode_start: bool = False, episode_key: str = "", **_):
        t0 = time.time()
        if episode_start:
            self._reset(episode_key or f"ep{time.time()}")
        ex = examples[0]
        frames = [np.asarray(f, dtype=np.uint8) for f in ex["image"]]   # [o(t-5), o(t)], 224 x 224
        z = L.encode_frames(self.model, np.stack(frames))
        row = {"key": self.key, "k": self.k}
        if self.active and self.prev is not None:
            ch = {**self.prev, "z_next": z[1][None]}
            split = self._update(ch, frames[1], ex["lang"], row)
            with torch.no_grad():
                row["drift"] = torch.sqrt(sum(((p - s) ** 2).sum() for p, s in zip(self.params, self.saved))).item() / self.w_norm
            self._debug(frames[1], split, row)
        cond = L.encode_cond(self.model, frames, z, ex["lang"], np.asarray(ex["state"], dtype=np.float32),
                             int(ex.get("embodiment_id", 24)))
        noise = torch.randn((1, R.H, self.action_dim), generator=self.gen_act, device=self.dev)
        if self.args.plan_n > 1:   # world model 로 후보 고르기 (ttt/plan.py). 후보 0 = frozen 이 뽑았을 행동
            t1 = time.time()
            g = torch.Generator(device=self.dev).manual_seed(self._seed("plan"))
            extra = torch.randn((self.args.plan_n - 1, R.H, self.action_dim), generator=g, device=self.dev)
            acts = L.sample(self.model, cond, "policy", torch.cat([noise, extra]))
            m = torch.zeros((1, R.H, self.action_dim), device=self.dev)
            m[..., :PL.N_ACT] = 1
            sc = PL.candidate_scores(self.model, cond, acts, m, g, {self.args.plan_score},
                                     self.args.plan_vg, self.args.plan_t)
            i = PL.pick(sc, self.args.plan_score)
            a = acts.clamp(-1, 1).mean(0, keepdim=True) if i < 0 else acts[i:i + 1]
            row["plan_pick"] = i
            row["t_plan"] = round(time.time() - t1, 3)
        else:
            a = L.sample(self.model, cond, "policy", noise)
        act, mask = self._executed(a)
        self.prev = {"cond": cond, "act": act, "mask": mask}
        self.k += 1
        if self.log:
            row["sec"] = round(time.time() - t0, 3)
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()
        return {"normalized_actions": a.float().cpu().numpy()}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--select", default="guided", help="none | guided | random | all | fixed:<g>")
    ap.add_argument("--tokens", default="instruction", choices=("instruction", "uniform", "distractor", "none"))
    ap.add_argument("--gate", action=argparse.BooleanOptionalAction, default=None,
                    help="L_rel 이 줄 때만 갱신을 남긴다. 기본: guided 만 켠다")
    ap.add_argument("--target", default="fd", choices=tuple(TASK), help="갱신 gradient 의 loss (보고서: world loss = fd)")
    ap.add_argument("--score-task", default="fd", choices=("fd", "vg"), help="L_rel 의 world loss")
    ap.add_argument("--lr", type=float, default=3e-4, help="nsgd: 한 스텝 ‖ΔW_G‖ / ‖W_G‖ (§5.1 과 같은 값)")
    ap.add_argument("--n-groups", type=int, default=4, help="ViT 24 블록을 같은 크기 연속 묶음으로")
    ap.add_argument("--eval-frac", type=float, default=0.5)
    ap.add_argument("--min-eval", type=int, default=2, help="영역 하나에 필요한 최소 evaluation 토큰 수")
    ap.add_argument("--update-draws", type=int, default=16)
    ap.add_argument("--score-draws", type=int, default=16)
    ap.add_argument("--grounding", default=str(REPO / "pretrained/grounding-dino-base"))
    ap.add_argument("--box-threshold", type=float, default=0.20)
    ap.add_argument("--text-threshold", type=float, default=0.20)
    ap.add_argument("--plan-n", type=int, default=1, help="행동 후보 수. 1 이면 후보 고르기 없음")
    ap.add_argument("--plan-score", default="vgmatch", choices=PL.SCORES)
    ap.add_argument("--plan-vg", type=int, default=4, help="vgmatch: video_gen 상상 샘플 수")
    ap.add_argument("--plan-t", type=int, default=4, help="idcycle: (t, noise) 수")
    ap.add_argument("--log", type=Path)
    ap.add_argument("--debug-dir", type=Path, help="박스 · evaluation 토큰을 그린 관측을 저장")
    ap.add_argument("--debug-every", type=int, default=5)
    ap.add_argument("--self-test", action="store_true", help="token_obs_loss == flow_loss 확인 후 종료")
    args = ap.parse_args(argv)
    s = args.select
    assert s in ("none", "guided", "random", "all") or (s.startswith("fixed:") and s[6:].isdigit()), s
    return args


def self_test(model):
    """token_obs_loss 가 lda_dit.flow_loss 와 같은 값인지 (fd, vg), 토큰 배치가 가정과 같은지."""
    head = model.action_model
    assert head.glob_len == G.N_GLOBAL and head.obs_len == G.GRID ** 2, (head.glob_len, head.obs_len)
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (3, 224, 224, 3), dtype=np.uint8)
    z = L.encode_frames(model, frames)
    assert z.shape[1] == G.N_TOKENS, z.shape
    cond = L.encode_cond(model, list(frames[:2]), z[:2], "pick the apple from the plate and place it in the bowl",
                         np.zeros((2, 58), np.float32), 24)
    act = torch.zeros((1, R.H, int(model.config.framework.action_model.action_dim)), device=head.device)
    gen = torch.Generator(device=head.device).manual_seed(0)
    t = R.draw_t(head, 4, gen)
    noise = torch.randn((4, *z.shape[1:]), generator=gen, device=head.device)
    with torch.no_grad():
        for task in ("forward_dynamics", "video_gen"):
            a = L.flow_loss(model, cond, task, t, noise, obs_target=z[2:3], actions=act, action_mask=act)
            b = token_obs_loss(model, cond, task, t, noise, z[2:3], act).mean(-1)
            print(f"[self-test] {task}: flow_loss={a.tolist()}  token mean={b.tolist()}")
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)
    print("[self-test] parse:", G.parse_targets("pick up the milk, place it into the microwave and close the microwave"),
          G.parse_targets("pick the eggplant from the placemat and place it in the bowl"),
          G.parse_targets("pick the can from the counter and place it on the level #2 of the the tiered shelf"))
    print("[self-test] ok")


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    model = L.load_model(str(R.CKPT), str(REPO / "pretrained"), f"/tmp/lda_ckpt_view_guided_{args.port or 0}")
    if args.self_test:
        self_test(model)
        return
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer

    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        (args.log.parent / f"{args.log.stem}_args.json").write_text(json.dumps(vars(args), indent=2, default=str))
    policy = GuidedTTTPolicy(model, args, args.log)
    desc = f"select={args.select} tokens={args.tokens} gate={policy.gate} target={args.target} lr={args.lr:g}"
    if args.plan_n > 1:
        desc += f" plan={args.plan_score}x{args.plan_n}"
    logger.info("guided TTT policy server: port %d, %s", args.port, desc)
    WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=args.port, idle_timeout=-1,
                          metadata={"env": "robocasa_gr1", "ttt": desc}).serve_forever()


if __name__ == "__main__":
    main()
