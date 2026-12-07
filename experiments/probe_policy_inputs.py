"""LDA-robocasa 의 policy 행동은 어느 입력을 읽는가.

청크 i 의 조건에서 한 가지 입력만 같은 에피소드의 다른 청크(i + 6) 것으로 바꾸고, 같은 노이즈로
policy 를 샘플해 행동 변화를 잰다. forward dynamics 로 예측한 장면(DINO latent)도 같이 잰다.

  dino  — MM-DiT 에 들어가는 DINO 관측 토큰 (Cond.curr)
  vl    — Qwen-VL 마지막 hidden (같은 관측 프레임을 Qwen-VL 이 본 결과)
  state — 고유수용 상태 (sin/cos)
  all   — 셋 다

replay TTT 에서 image_ff W_down 갱신이 장면 예측은 바꾸면서 행동은 전혀 못 바꾼 이유를 확인한다.

  python experiments/probe_policy_inputs.py [--episodes 0:1] [--tasks all]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--episodes", default="0:1")
    ap.add_argument("--offset", type=int, default=6, help="바꿔 넣을 청크와의 거리")
    args = ap.parse_args()

    model = L.load_model(str(R.CKPT), str(REPO / "pretrained"), "/tmp/lda_ckpt_view_probe")
    stats = model.norm_stats["gr1"]["action"]
    dev = model.action_model.device
    tasks = R.list_tasks() if args.tasks == "all" else args.tasks.split(",")
    res = {k: {"act": [], "scene": []} for k in ("dino", "vl", "state", "all")}
    act_err, scene_err = [], []
    for task in tasks:
        for ep in R.pick_episodes(task, args.episodes):
            frames, steps, lang, _ = R.demo_steps(task, ep, stats, R.H, "none")
            chunks = R.build_chunks(model, frames, steps, lang, 1000, 138)
            gen = torch.Generator(device=dev).manual_seed(R.seed_of(task, ep, "probe"))
            na = torch.randn((4, *chunks[0].act.shape[1:]), generator=gen, device=dev)
            no = torch.randn((4, *chunks[0].z_next.shape[1:]), generator=gen, device=dev)
            for i in range(1, len(chunks) - args.offset, 4):
                ch, o = chunks[i], chunks[i + args.offset]
                m = ch.mask.expand(len(na), -1, -1)   # 노이즈 개수만큼 — 분모도 샘플 수를 세야 한다

                def run(c):
                    return (L.sample(model, c, "policy", na),
                            L.sample(model, c, "forward_dynamics", no, actions=ch.act))

                a0, z0 = run(ch.cond)
                act_err.append(((((a0.clamp(-1, 1) - ch.act) ** 2) * m).sum() / m.sum()).item())
                scene_err.append(((z0 - ch.z_next) ** 2).mean().item())
                for k, c in (("dino", dataclasses.replace(ch.cond, curr=o.cond.curr)),
                             ("vl", dataclasses.replace(ch.cond, vl=o.cond.vl, vl_mask=o.cond.vl_mask)),
                             ("state", dataclasses.replace(ch.cond, state=o.cond.state)),
                             ("all", o.cond)):
                    a1, z1 = run(c)
                    res[k]["act"].append(((((a1 - a0) ** 2) * m).sum() / m.sum()).item())
                    res[k]["scene"].append(((z1 - z0) ** 2).mean().item())
            print(f"{task} ep{ep}: {len(res['all']['act'])} pairs so far", flush=True)

    n = len(act_err)
    print(f"\n{n} 청크 쌍. 기준: frozen 행동 오차 {np.mean(act_err):.2e}, 장면 오차 {np.mean(scene_err):.2e}")
    print("| 바꾼 입력 | 행동 변화 (MSE) | 장면 예측 변화 (MSE) |\n|---|---:|---:|")
    for k, v in res.items():
        print(f"| {k} | {np.mean(v['act']):.2e} | {np.mean(v['scene']):.2e} |")


if __name__ == "__main__":
    main()
