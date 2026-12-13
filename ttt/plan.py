"""World model 로 행동 후보를 고른다 (test-time planning, 가중치는 고치지 않는다).

쿼리마다 policy 에서 행동 청크 후보 N 개를 뽑고, 같은 모델의 world model 로 후보마다 점수를 매겨 하나를 고른다.

  single   후보 0 (= frozen 이 뽑았을 행동). 대조군
  medoid   다른 후보들과의 평균 거리가 가장 작은 후보 (world model 없이 '다수결'). 대조군
  vgmatch  행동 없이 상상한 다음 장면(video_gen, 지시문 조건) 과 후보의 예측 다음 장면(forward_dynamics) 이
           가장 가까운 후보 — "지시에 맞는 미래로 가는 행동"
  idcycle  후보로 예측한 다음 장면에서 거꾸로 행동을 맞힐 때(inverse_dynamics flow loss) 가장 잘 맞는 후보
           — "world model 이 말이 된다고 보는 행동"

모든 후보는 같은 fd 노이즈 · 같은 (t, noise) 로 평가한다 (후보 간 차이가 노이즈가 아니라 행동에서 오도록).
점수는 낮을수록 좋다.
"""

from __future__ import annotations

import torch

from ttt.adapters import lda_dit as L

SCORES = ("single", "medoid", "mean", "vgmatch", "vgpatch", "vgglob", "vgmin", "idcycle")
VG = ("vgmatch", "vgpatch", "vgglob", "vgmin")
N_GLOBAL = 5   # DINO 토큰 앞 5 개 = cls + register 4
N_ACT = 29   # 모델이 쓰는 행동 차원 (나머지는 padding)


def _draw_t(head, n: int, gen: torch.Generator) -> torch.Tensor:
    """replay_ttt.draw_t 와 같은 층화 추출 (upstream sample_time 분포)."""
    cfg = head.config
    u = (torch.arange(n, device=gen.device) + torch.rand(n, generator=gen, device=gen.device)) / n
    return (cfg.noise_s - u ** (1.0 / cfg.noise_beta_alpha)) / cfg.noise_s


@torch.no_grad()
def candidate_scores(model, cond: L.Cond, acts: torch.Tensor, mask: torch.Tensor, gen: torch.Generator,
                     need, n_vg: int = 4, n_t: int = 4) -> dict[str, torch.Tensor]:
    """acts: (N, 16, D) policy 샘플 (정규화, clip 전). mask: (1, 16, D) 유효 차원.
    반환: 점수 이름 -> (N,) float, 낮을수록 좋음. single 은 후보 0 만 0."""
    head = model.action_model
    dev = acts.device
    N = acts.shape[0]
    a = acts.clamp(-1, 1)   # 실행 전 PolicyWarper 가 자른다
    out: dict[str, torch.Tensor] = {}
    if "single" in need:
        out["single"] = torch.arange(N, device=dev, dtype=torch.float32)
    if "medoid" in need:
        x = a[:, :, :N_ACT].reshape(N, -1).float()
        out["medoid"] = torch.cdist(x, x).mean(1)
    if "mean" in need:   # 고르지 않고 후보 평균을 실행한다 (pick 이 -1 을 돌려준다)
        out["mean"] = torch.full((N,), float("nan"), device=dev)
    if set(need) & {*VG, "idcycle"}:
        z_shape = (head.obs_len + head.glob_len, cond.curr.shape[2] // 2)   # (201, 384)
        n0 = torch.randn((1, *z_shape), generator=gen, device=dev).expand(N, -1, -1).contiguous()
        z_fd = L.sample(model, cond, "forward_dynamics", n0, actions=a)          # (N, 201, 384)
        if set(need) & set(VG):
            nv = torch.randn((n_vg, *z_shape), generator=gen, device=dev)
            zs = L.sample(model, cond, "video_gen", nv)                         # (n_vg, 201, 384)
            z_vg = zs.mean(0, keepdim=True)
            d = (z_fd - z_vg) ** 2
            out["vgmatch"] = d.mean(dim=(1, 2))                    # 전체 토큰
            out["vgpatch"] = d[:, N_GLOBAL:].mean(dim=(1, 2))      # 패치 토큰만 (장면 배치)
            out["vgglob"] = d[:, :N_GLOBAL].mean(dim=(1, 2))       # 전역 토큰만 (장면 요약)
            out["vgmin"] = torch.cdist(z_fd.flatten(1), zs.flatten(1)).min(1).values   # 가장 가까운 상상 샘플
        if "idcycle" in need:
            t = _draw_t(head, n_t, gen).repeat(N)                                   # (N*n_t,)
            noise = torch.randn((n_t, *a.shape[1:]), generator=gen, device=dev).repeat(N, 1, 1)
            loss = L.flow_loss(model, cond, "inverse_dynamics", t, noise,
                               obs_target=z_fd.repeat_interleave(n_t, 0),
                               actions=a.repeat_interleave(n_t, 0), action_mask=mask)
            out["idcycle"] = loss.view(N, n_t).mean(1)
    return out


def pick(scores: dict[str, torch.Tensor], name: str) -> int:
    """고른 후보 번호. mean 이면 -1 (후보 평균을 실행)."""
    if name == "mean":
        return -1
    return int(torch.argmin(scores[name]).item())
