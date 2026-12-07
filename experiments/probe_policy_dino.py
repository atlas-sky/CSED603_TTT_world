"""LDA-robocasa policy 가 MM-DiT 의 DINO 장면 토큰을 행동에 쓰는가 — 전문가 행동 기준으로 잰다.

학습에 안 쓰인 전문가 데모(heldout)의 청크마다, 조건 하나만 바꿔 policy 를 같은 노이즈로 샘플하고
전문가 행동과의 오차가 얼마나 커지는지 본다. probe_policy_inputs.py 는 '행동이 얼마나 변하나' 만 봤다.

  dino_time   DINO 장면 토큰(Cond.curr)을 같은 에피소드 6 청크 뒤 것으로
  dino_task   다른 태스크 에피소드의 같은 위치 청크 것으로
  dino_noise  같은 평균 · 표준편차의 가우시안 노이즈로
  vl_time     Qwen-VL 특징을 같은 에피소드 6 청크 뒤 것으로 (지시문은 같고 이미지만 다르다)
  vl_task     다른 태스크 것으로 (이미지와 지시문이 모두 다르다)
  state_time  상태를 6 청크 뒤 것으로

같은 조건 교체가 forward dynamics 의 장면 예측을 얼마나 망가뜨리는지도 함께 잰다 (DINO 경로가 살아 있다는 대조).

  python experiments/probe_policy_dino.py [--episodes 0:1]
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments")]
import replay_ttt as R  # noqa: E402
from ttt.adapters import lda_dit as L  # noqa: E402

OFFSET = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="0:1", help="heldout_selection.json 순서의 구간")
    args = ap.parse_args()

    model = L.load_model(str(R.CKPT), str(REPO / "pretrained"), "/tmp/lda_ckpt_view_probe_dino")
    stats = model.norm_stats["gr1"]["action"]
    dev = model.action_model.device
    sel = R.heldout_selection()
    a, b = (int(x) for x in args.episodes.split(":"))
    eps = []
    for task in sorted(sel):
        for ep in sel[task]["episodes"][a:b]:
            frames, steps, lang, _ = R.demo_steps(task, ep, stats, R.H, "none", heldout=True)
            eps.append((task, ep, R.build_chunks(model, frames, steps, lang, 1000, 138)))
    print(f"{len(eps)} episodes loaded", flush=True)

    names = ["none", "dino_time", "dino_task", "dino_noise", "vl_time", "vl_task", "state_time"]
    act = {n: [] for n in names}
    scene = {n: [] for n in names}
    for i, (task, ep, chunks) in enumerate(eps):
        other = eps[(i + 1) % len(eps)][2]   # 다른 태스크 에피소드
        gen = torch.Generator(device=dev).manual_seed(R.seed_of(task, ep, "probe_dino"))
        na = torch.randn((4, *chunks[0].act.shape[1:]), generator=gen, device=dev)
        no = torch.randn((4, *chunks[0].z_next.shape[1:]), generator=gen, device=dev)
        for k in range(1, len(chunks)):
            ch = chunks[k]
            later = chunks[(k + OFFSET) % len(chunks)]
            oth = other[min(round(k / len(chunks) * len(other)), len(other) - 1)]
            c = ch.cond
            noise = torch.randn(c.curr.shape, generator=gen, device=dev) * c.curr.std(dim=1, keepdim=True) + c.curr.mean(dim=1, keepdim=True)
            conds = {
                "none": c,
                "dino_time": dataclasses.replace(c, curr=later.cond.curr),
                "dino_task": dataclasses.replace(c, curr=oth.cond.curr),
                "dino_noise": dataclasses.replace(c, curr=noise),
                "vl_time": dataclasses.replace(c, vl=later.cond.vl, vl_mask=later.cond.vl_mask),
                "vl_task": dataclasses.replace(c, vl=oth.cond.vl, vl_mask=oth.cond.vl_mask),
                "state_time": dataclasses.replace(c, state=later.cond.state),
            }
            m = ch.mask.expand(len(na), -1, -1)
            for n, cc in conds.items():
                ap_ = L.sample(model, cc, "policy", na).clamp(-1, 1)
                act[n].append((((ap_ - ch.act) ** 2) * m).sum().item() / m.sum().item())
                zp = L.sample(model, cc, "forward_dynamics", no, actions=ch.act)
                scene[n].append(((zp - ch.z_next) ** 2).mean().item())
        print(f"{task} ep{ep}: {len(act['none'])} chunks so far", flush=True)

    base_a, base_s = np.mean(act["none"]), np.mean(scene["none"])
    print(f"\n{len(act['none'])} 청크, {len(eps)} 에피소드 (학습 외 전문가 데모)")
    print("| 바꾼 조건 | 행동 오차 (전문가 대비 MSE) | 배율 | 중앙값 | 장면 예측 오차 (MSE) | 배율 |")
    print("|---|---:|---:|---:|---:|---:|")
    for n in names:
        print(f"| {n} | {np.mean(act[n]):.4f} | ×{np.mean(act[n]) / base_a:.2f} | {np.median(act[n]):.5f} | "
              f"{np.mean(scene[n]):.4f} | ×{np.mean(scene[n]) / base_s:.2f} |")


if __name__ == "__main__":
    main()
