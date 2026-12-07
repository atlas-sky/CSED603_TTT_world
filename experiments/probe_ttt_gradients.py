"""closed-loop TTT(id → ViT)가 실제로 무엇을 배우는지: 같은 청크에서 갱신 신호를 바꿔 가며 ViT gradient 방향을 비교한다.

카메라를 옮긴 closed-loop 기록(frozen 이 실제로 실행한 행동과 그 결과 화면)을 쓴다. 청크마다 같은 (t, noise) 로
  id        두 장면 (지금, 실제 다음) -> 실행한 행동        (closed-loop 에서 쓴 갱신)
  id_noconseq  다음 장면 자리에 지금 장면                   (행동의 결과 정보를 뺀다)
  id_wrong  다음 장면 자리에 다른 태스크 에피소드의 장면       (틀린 결과)
  pol       policy loss, 지금 장면 -> 실행한 행동           (결과 없이 자기 행동 다시 맞히기)
  id_again  id 와 같은 신호, 다른 (t, noise)               (노이즈만 다를 때 방향이 얼마나 흔들리나: 기준선)
의 gradient 를 구해 id 와의 코사인 유사도와 크기 비를 낸다. id_noconseq · pol 이 id_again 만큼 id 와 같은 방향이면
다음 장면(행동의 결과)은 갱신에 거의 쓰이지 않는다는 뜻이다.

  python experiments/probe_ttt_gradients.py [--run cl_cam_frozen] [--seeds 0:2] [--every 6]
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

SIGNALS = ("id", "id_noconseq", "id_wrong", "pol", "id_again")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="cl_cam_frozen", help="results/rollouts/<run>")
    ap.add_argument("--seeds", default="0:1")
    ap.add_argument("--every", type=int, default=6, help="몇 청크마다 하나씩 볼까")
    args = ap.parse_args()

    model = L.load_model(str(R.CKPT), str(REPO / "pretrained"), "/tmp/lda_ckpt_view_probe_grad")
    mods = L.vit_down_projs(model, range(24))
    for m in mods:
        m.float()
    params = [m.weight for m in mods]
    for p in params:
        p.requires_grad_(True)
    head, dev = model.action_model, model.action_model.device
    stats = model.norm_stats["gr1"]["action"]
    root = REPO / "results/rollouts" / args.run
    a, b = (int(x) for x in args.seeds.split(":"))

    eps = []
    for task_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for seed in range(a, b):
            f = task_dir / f"ep{seed:03d}.npz"
            if f.exists():
                frames, steps, lang, _ = R.rollout_steps(f, stats, "none")   # 기록된 화면에 이미 이동이 걸려 있다
                eps.append((task_dir.name, R.build_chunks(model, frames, steps, lang, 1000, 138)))
    print(f"{len(eps)} episodes", flush=True)

    def grad(ch, task, obs_target, t, noise):
        cond = dataclasses.replace(ch.cond, vl=L.vlm_hidden(model, ch.cond.vlm_inputs))
        loss = L.flow_loss(model, cond, task, t, noise, obs_target=obs_target, actions=ch.act, action_mask=ch.mask).mean()
        g = torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True)
        return torch.cat([x.flatten() for x in g]).float(), loss.item()

    cos = {s: [] for s in SIGNALS[1:]}
    ratio = {s: [] for s in SIGNALS[1:]}
    losses = {s: [] for s in SIGNALS}
    for i, (task, chunks) in enumerate(eps):
        other = eps[(i + len(eps) // 2) % len(eps)][1]
        for k in range(1, len(chunks), args.every):
            ch = chunks[k]
            gen = torch.Generator(device=dev).manual_seed(R.seed_of(task, k, "probe_grad"))
            t = R.draw_t(head, 16, gen)
            noise = torch.randn((16, *ch.act.shape[1:]), generator=gen, device=dev)
            t2 = R.draw_t(head, 16, gen)
            noise2 = torch.randn((16, *ch.act.shape[1:]), generator=gen, device=dev)
            wrong = other[min(k, len(other) - 1)].z_next
            g, lv = {}, {}
            for name, task_, obs, tt, nn in (("id", "inverse_dynamics", ch.z_next, t, noise),
                                             ("id_noconseq", "inverse_dynamics", ch.z_now, t, noise),
                                             ("id_wrong", "inverse_dynamics", wrong, t, noise),
                                             ("pol", "policy", ch.z_next, t, noise),
                                             ("id_again", "inverse_dynamics", ch.z_next, t2, noise2)):
                g[name], lv[name] = grad(ch, task_, obs, tt, nn)
            for name in SIGNALS:
                losses[name].append(lv[name])
            for name in SIGNALS[1:]:
                cos[name].append(torch.nn.functional.cosine_similarity(g["id"], g[name], dim=0).item())
                ratio[name].append((g[name].norm() / g["id"].norm()).item())
        print(f"{task}: {len(cos['pol'])} chunks so far", flush=True)

    n = len(cos["pol"])
    print(f"\n{n} 청크, {len(eps)} 에피소드 ({args.run})")
    print(f"갱신 전 loss: " + ", ".join(f"{s} {np.mean(losses[s]):.5f}" for s in SIGNALS))
    print("| 갱신 신호 | id 와의 코사인 유사도 (평균) | 중앙값 | 크기 비 ‖g‖/‖g_id‖ |\n|---|---:|---:|---:|")
    for s in SIGNALS[1:]:
        print(f"| {s} | {np.mean(cos[s]):.3f} | {np.median(cos[s]):.3f} | {np.mean(ratio[s]):.2f} |")


if __name__ == "__main__":
    main()
