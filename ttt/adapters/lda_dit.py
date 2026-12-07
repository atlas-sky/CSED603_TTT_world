"""LDA-1B 의 MM-DiT 를 W_down fast weight 실험용으로 직접 구동한다.

QwenMMDiT.forward() 를 그대로 쓰지 않는 이유:
  1. 매 호출마다 Qwen-VL(4B) 과 DINOv3 를 다시 돌린다. 둘 다 W_down 과 무관하므로 청크마다
     한 번만 계산해 Cond 로 들고 있으면 된다. replay 는 같은 청크를 frozen / 적응 모델로
     여러 번 평가하므로 이 차이가 크다.
  2. 노이즈와 시각 t 를 내부에서 뽑는다. frozen 과 적응 모델을 같은 노이즈로 비교(paired)하려면
     밖에서 넣어야 한다.
  3. task 가 한 종류뿐인 배치에서 policy / inverse_dynamics 가 터진다.
     get_next_obs_tokens() 의 `[-len(obs_indices):]` 가 len 0 이면 `[-0:]` = 전체가 되어
     obs_velocity(0개) 와 모양이 어긋난다.

여기 함수들은 MMDiT_ActionHeader.forward / predict_action 의 수식을 그대로 옮긴 것이다.
upstream forward() 와의 수치 일치는 experiments/replay_ttt.py --verify 로 확인한다.

upstream 과 일부러 다른 점 하나: MMDiT_ActionHeader.video_gen() 은 position embedding 을
더하지 않는다(forward / predict_action 은 더한다). 학습 경로와 맞추기 위해 sample() 은
모든 task 에서 더한다.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

_LDA_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "LDA-1B"

_TASK_EMB = {
    "policy": "policy_embedding",
    "forward_dynamics": "fd_embedding",
    "inverse_dynamics": "id_embedding",
    "video_gen": "vg_embedding",
}
STREAMS = ("image", "action", "both")


@dataclass
class Cond:
    """한 청크 시점의 조건. MM-DiT W_down 과 무관하므로 한 번만 만든다.

    Qwen-VL 의 W_down 을 적응시킬 때만 vl 이 바뀐다 — 그때는 vlm_inputs 로 vlm_hidden() 을 다시 부른다.
    """

    vl: torch.Tensor        # (1, L, 2560) Qwen-VL 마지막 hidden
    vl_mask: torch.Tensor   # (1, L)       upstream 처럼 float 로 넘긴다
    curr: torch.Tensor      # (1, 201, 384*obs_horizon) DINO, 시간축을 채널로 접은 것 "(c t)"
    state: torch.Tensor     # (1, obs_horizon, 58) sin/cos
    emb_id: torch.Tensor    # (1,) int32
    vlm_inputs: dict | None = None   # Qwen-VL processor 출력 (토큰 + 이미지 패치), 다시 계산할 때 쓴다


def load_model(checkpoint: str, pretrained_root: str, view_dir: str, device: str = "cuda"):
    """Qwen-VL 은 bf16, action_model(MM-DiT + DINO) 은 fp32 로 올린다.

    W_down 갱신량은 ‖W‖ 의 1e-3 수준이라 bf16(가수부 8비트, 상대 정밀도 ~4e-3)에 그대로
    더하면 반올림으로 사라진다. 그래서 가중치는 fp32 로 두고 연산만 bf16 autocast 로 한다
    (학습 때와 같은 구성).
    """
    if str(_LDA_ROOT) not in sys.path:
        sys.path.insert(0, str(_LDA_ROOT))
    from lda.model.framework.base_framework import baseframework

    from ttt.adapters.lda import make_local_checkpoint_view

    ckpt = make_local_checkpoint_view(checkpoint, view_dir, {
        "framework.qwenvl.base_vlm": f"{pretrained_root}/vlm/Qwen3-VL-4B-Instruct",
        "framework.action_model.vision_encoder_path": pretrained_root,
    })
    model = baseframework.from_pretrained(ckpt)
    model.qwen_vl_interface.to(torch.bfloat16)
    model.action_model.float()
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ------------------------------------------------------------------ 조건 인코딩
@torch.no_grad()
def encode_frames(model, frames: np.ndarray, microbatch: int = 64) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 201, 384) DINO 토큰 (cls + register 4 + patch 196), fp32."""
    head = model.action_model
    out = []
    for i in range(0, len(frames), microbatch):
        x = torch.from_numpy(frames[i:i + microbatch]).permute(0, 3, 1, 2)[None, None]   # b v t c h w
        x = x.to(head.device, dtype=torch.bfloat16)   # upstream 도 0..255 값을 bf16 으로 넘긴다
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = head.transform_obs(x, 1, 1, x.shape[2])
            out.append(head.encode_future_img(x).float())
    return torch.cat(out, dim=0)


@torch.no_grad()
def encode_cond(model, history: list[np.ndarray], hist_tokens: torch.Tensor, lang: str,
                state: np.ndarray, embodiment_id: int) -> Cond:
    """history: obs_horizon 개 프레임 (224, 224, 3) uint8, 오래된 것부터.
    hist_tokens: 같은 프레임들의 encode_frames() 결과 (obs_horizon, 201, 384).

    Qwen-VL 입력은 QwenMMDiT.predict_action 과 같은 경로로 만든다.
    """
    from deployment.model_server.tools.image_tools import to_pil_preserve
    from lda.training.trainer_utils.trainer_tools import resize_images

    images = [to_pil_preserve(list(history))]
    size = getattr(model.config.datasets.vla_data, "image_size", None)
    if size:
        images = resize_images(images, target_size=size)
    inputs = model.qwen_vl_interface.build_qwenvl_inputs(images=images, instructions=[lang])
    vl = vlm_hidden(model, inputs)

    dev = vl.device
    curr = rearrange(hist_tokens, "t n c -> 1 n (c t)")   # upstream: "(b v t) n c -> b (v n) (c t)"
    return Cond(
        vl=vl,
        vl_mask=inputs["attention_mask"].to(dev, dtype=vl.dtype),
        curr=curr.to(dev),
        state=torch.as_tensor(state, dtype=torch.float32, device=dev)[None],
        emb_id=torch.tensor([embodiment_id], dtype=torch.int32, device=dev),
        vlm_inputs=inputs,
    )


def vlm_hidden(model, inputs) -> torch.Tensor:
    """Qwen-VL 마지막 hidden (1, L, 2560). no_grad 밖에서 부르면 Qwen-VL W_down 까지 gradient 가 흐른다."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.qwen_vl_interface(**inputs, output_attentions=False, output_hidden_states=True, return_dict=True)
    return out.hidden_states[-1]


# ------------------------------------------------------------------ MM-DiT 한 번
def _dit(head, c: Cond, obs_feat: torch.Tensor, act_feat: torch.Tensor, t_disc: torch.Tensor, task: str):
    """MMDiT_ActionHeader.forward 의 6–7 단계. obs_feat: (R, 201, 384), act_feat: (R, 16, 1536)."""
    R = obs_feat.shape[0]
    emb = c.emb_id.expand(R)
    obs_tokens = head.obs_merger(torch.cat([c.curr.expand(R, -1, -1), obs_feat], dim=-1))
    action_features = torch.cat([head.state_encoder(c.state.expand(R, -1, -1), emb), act_feat], dim=1)
    if head.config.add_pos_embed:
        n_obs, dev = obs_tokens.shape[1], obs_tokens.device
        obs_tokens = obs_tokens + head.position_embedding(torch.arange(n_obs, device=dev)).unsqueeze(0)
        ids = torch.arange(n_obs, n_obs + action_features.shape[1], device=dev)
        action_features = action_features + head.position_embedding(ids).unsqueeze(0)
    return head.model(
        image_tokens=obs_tokens,
        action_tokens=action_features,
        text_tokens=c.vl.expand(R, -1, -1),
        register_tokens=head.register_tokens.weight.unsqueeze(0).expand(R, -1, -1),
        text_mask=c.vl_mask.expand(R, -1),
        time_cond=t_disc,
        task_embedding=getattr(head, _TASK_EMB[task]).unsqueeze(0).expand(R, -1),
    )


def _clean_action_feat(head, actions, R, emb):
    t1 = torch.full((R,), head.num_timestep_buckets, dtype=torch.long, device=actions.device)
    return head.action_encoder(actions.expand(R, -1, -1), t1, emb)


def _learnable_obs(head, R):
    return head.next_obs_learnable_tokens[None, None].expand(R, head.obs_len + head.glob_len, -1)


def flow_loss(model, c: Cond, task: str, t: torch.Tensor, noise: torch.Tensor, *,
              obs_target: torch.Tensor | None = None, actions: torch.Tensor | None = None,
              action_mask: torch.Tensor | None = None) -> torch.Tensor:
    """task 하나의 flow matching loss, 샘플별 (R,).

    t     : (R,) 연속 시각. 1 이 깨끗한 데이터 (upstream sample_time 과 같은 규약)
    noise : 예측 대상(action 또는 obs)과 같은 모양 (R, ...)
    obs_target : (1, 201, 384) 미래(또는 재구성할) 관측의 DINO latent
    actions / action_mask : (1, 16, 138) 정규화된 실행 행동 / 유효 차원 마스크
    """
    head = model.action_model
    R = t.shape[0]
    emb = c.emb_id.expand(R)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t_disc = (t * head.num_timestep_buckets).long()
        if task in ("policy", "inverse_dynamics"):
            x1 = actions.expand(R, -1, -1)
            tt = t[:, None, None]
            noisy = (1 - tt) * noise + tt * x1
            vel = x1 - noise
            act_feat = head.action_encoder(noisy, t_disc, emb)
            obs_feat = _learnable_obs(head, R) if task == "policy" else obs_target.expand(R, -1, -1)
            _, act_tok = _dit(head, c, obs_feat, act_feat, t_disc, task)
            pred = head.action_decoder(act_tok, emb)[:, -x1.shape[1]:]
            mask = action_mask.expand(R, -1, -1)
            if task == "inverse_dynamics":
                k = head.future_obs_index
                pred, vel, mask = pred[:, :k], vel[:, :k], mask[:, :k]
            err = (pred.float() - vel.float()) ** 2 * mask
            return err.sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) + 1e-8)

        x1 = obs_target.expand(R, -1, -1)
        tt = t[:, None, None]
        noisy = (1 - tt) * noise + tt * x1
        vel = x1 - noise
        if task == "forward_dynamics":
            act_feat = _clean_action_feat(head, actions, R, emb)
        else:
            act_feat = head.action_learnable_tokens.weight.unsqueeze(0).expand(R, -1, -1)
        img_tok, _ = _dit(head, c, noisy, act_feat, t_disc, task)
        pred = head.obs_projector(img_tok)[:, -(head.obs_len + head.glob_len):]
        return ((pred.float() - vel.float()) ** 2).mean(dim=(1, 2))


@torch.no_grad()
def sample(model, c: Cond, task: str, noise: torch.Tensor, *, actions: torch.Tensor | None = None,
           steps: int | None = None) -> torch.Tensor:
    """Euler 적분 샘플링 (predict_action 과 같은 시간 격자). noise 의 배치 S 개를 한 번에.

    policy           -> (S, 16, 138) 정규화된 행동
    forward_dynamics -> (S, 201, 384) 실행 행동 조건 미래 DINO latent
    video_gen        -> (S, 201, 384) 행동 없이 예측한 미래 DINO latent
    """
    head = model.action_model
    steps = steps or head.num_inference_timesteps
    S = noise.shape[0]
    emb = c.emb_id.expand(S)
    x = noise.clone()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if task == "forward_dynamics":
            act_feat = _clean_action_feat(head, actions, S, emb)
        elif task == "video_gen":
            act_feat = head.action_learnable_tokens.weight.unsqueeze(0).expand(S, -1, -1)
        for i in range(steps):
            t_disc = torch.full((S,), int(i / steps * head.num_timestep_buckets), dtype=torch.long, device=x.device)
            if task == "policy":
                _, tok = _dit(head, c, _learnable_obs(head, S), head.action_encoder(x, t_disc, emb), t_disc, task)
                v = head.action_decoder(tok, emb)[:, -x.shape[1]:]
            else:
                img_tok, _ = _dit(head, c, x, act_feat, t_disc, task)
                v = head.obs_projector(img_tok)[:, -(head.obs_len + head.glob_len):]
            x = x + v.float() / steps
    return x


# ------------------------------------------------------------------ fast weight
def qwen_down_projs(model, layers) -> list[torch.nn.Linear]:
    """Qwen-VL 언어 모델 블록의 MLP down_proj (9728 -> 2560). In-Place TTT 가 fast weight 로 쓰는 원래 자리다.

    LDA 는 마지막 hidden 을 MM-DiT 의 cross-attention 으로 읽으므로, LDA 의 어떤 loss 든 여기까지 gradient 가 닿는다.
    """
    blocks = model.qwen_vl_interface.model.model.language_model.layers
    return [blocks[i].mlp.down_proj for i in layers]


def vit_down_projs(model, layers) -> list[torch.nn.Linear]:
    """Qwen-VL 비전 인코더(ViT 24 블록) MLP 의 linear_fc2 (4096 -> 1024). 화면 분포가 바뀌면 가장 먼저 어긋나는 곳이다.

    블록 5, 11, 17 의 출력은 deepstack 으로 언어 모델 앞쪽 층에도 바로 들어간다.
    """
    blocks = model.qwen_vl_interface.model.model.visual.blocks
    return [blocks[i].mlp.linear_fc2 for i in layers]


def ffn_down_weights(model, stream: str, layers) -> list[torch.nn.Parameter]:
    """MM-DiT 블록의 FFN down projection 가중치 (1536 x 6144).

    diffusers FeedForward.net = [GELU(proj: 1536->6144), Dropout, Linear(6144->1536), Dropout]
    이므로 net[2] 가 W_down 이다. image_ff 는 관측 토큰, action_ff 는 상태+행동 토큰 전용 expert.
    """
    if stream not in STREAMS:
        raise ValueError(f"stream 은 {STREAMS} 중 하나: {stream}")
    blocks = model.action_model.model.blocks
    out = []
    for i in layers:
        if stream in ("image", "both"):
            out.append(blocks[i].image_ff.net[2].weight)
        if stream in ("action", "both"):
            out.append(blocks[i].action_ff.net[2].weight)
    return out
