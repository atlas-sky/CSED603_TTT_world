"""World model 후보 고르기 (ttt/plan.py) 오프라인 선별: 고른 행동이 전문가 행동에 더 가까운가.

학습 외 전문가 데모(--heldout, 기본 --shift camera) 의 청크마다 policy 후보 N 개를 뽑고, 점수별로 고른 후보의
전문가 대비 행동 MSE 를 기록한다. 후보 0 의 노이즈는 replay_ttt.evaluate 와 무관하게 (task, ep, k) 로 정한다.
oracle(전문가에 가장 가까운 후보) 과 후보 평균도 같이 적는다.

  python experiments/plan_offline.py --run plan_heldcam --heldout --shift camera --episodes 1:4 --n 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments")]
import replay_ttt as R  # noqa: E402
from ttt import plan as P  # noqa: E402
from ttt.adapters import lda_dit as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--episodes", default="1:4")
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--shift", default="camera")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--n-vg", type=int, default=4)
    ap.add_argument("--n-t", type=int, default=4)
    ap.add_argument("--max-chunks", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    out_dir = REPO / "results/plan" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    a, b = (int(x) for x in args.episodes.split(":"))
    if args.heldout:
        sel = R.heldout_selection()
        jobs = [(t, e) for t in sorted(sel) for e in sel[t]["episodes"][a:b]]
    else:
        jobs = [(t, e) for t in R.list_tasks() for e in R.pick_episodes(t, args.episodes)]
    jobs = jobs[args.shard::args.num_shards]

    model = L.load_model(str(R.CKPT), str(REPO / "pretrained"), f"/tmp/lda_ckpt_view_plan_{args.shard}")
    stats = model.norm_stats["gr1"]["action"]
    D = int(model.config.framework.action_model.action_dim)
    dev = model.action_model.device
    path = out_dir / f"shard{args.shard}.jsonl"
    done = {(json.loads(l)["task"], json.loads(l)["ep"]) for l in open(path)} if path.exists() else set()
    out = open(path, "a")
    names = [s for s in P.SCORES if s != "mean"]   # mean 은 아래에서 따로
    for task, ep in jobs:
        if (task, ep) in done:
            continue
        t0 = time.time()
        frames, steps, lang, _ = R.demo_steps(task, ep, stats, R.H, args.shift, args.heldout)
        chunks = R.build_chunks(model, frames, steps, lang, args.max_chunks, D)
        rows = []
        for ch in chunks:
            g = torch.Generator(device=dev).manual_seed(R.seed_of(task, ep, ch.k, "plan"))
            noise = torch.randn((args.n, R.H, D), generator=g, device=dev)
            acts = L.sample(model, ch.cond, "policy", noise)
            sc = P.candidate_scores(model, ch.cond, acts, ch.mask, g, names, args.n_vg, args.n_t)
            m = ch.mask
            err = (((acts.clamp(-1, 1) - ch.act) ** 2 * m).sum(dim=(1, 2)) / m.sum()).float()
            mean_a = acts.clamp(-1, 1).mean(0, keepdim=True)
            row = {"task": task, "ep": ep, "k": ch.k,
                   "oracle": err.min().item(),
                   "mean": ((((mean_a - ch.act) ** 2) * m).sum() / m.sum()).item(),
                   "cand_err": [round(x, 6) for x in err.tolist()]}
            for nm in names:
                row[nm] = err[P.pick(sc, nm)].item()
            rows.append(row)
        out.writelines(json.dumps(r) + "\n" for r in rows)
        out.flush()
        print(f"{task} ep{ep}: {len(chunks)} chunks {time.time() - t0:.0f}s", flush=True)
        del chunks
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
