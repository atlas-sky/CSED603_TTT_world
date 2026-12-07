"""closed-loop 수집 결과(collect_rollouts.sh) 두 조건의 성공률을 같은 (태스크, seed) 장면끼리 짝지어 비교한다.

  python scripts/summarize_closed_loop.py results/rollouts/cl_cam_frozen results/rollouts/cl_cam_ttt
"""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np


def load(run: Path) -> dict:
    out = {}
    for f in sorted(run.glob("*/ep*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        d = np.load(f)
        out[(f.parent.name, int(d["seed"]))] = bool(d["success"].any())
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """한쪽만 성공한 쌍 b, c 에 대한 양측 정확 검정 p 값."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def drift_stats(run: Path):
    rows = [json.loads(line) for f in run.glob("server_slot*.jsonl") for line in open(f)]
    last = {}
    for r in rows:
        if "drift" in r:
            last[r["key"]] = r["drift"]
    return (np.mean(list(last.values())), len(last)) if last else (None, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path, help="비교 기준 (frozen)")
    ap.add_argument("other", type=Path, help="비교 대상 (TTT)")
    args = ap.parse_args()
    a, b = load(args.base), load(args.other)
    keys = sorted(set(a) & set(b))
    x = np.array([a[k] for k in keys], dtype=float)
    y = np.array([b[k] for k in keys], dtype=float)
    n = len(keys)
    only_a, only_b = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    rng = np.random.default_rng(0)
    boot = [np.mean(y[i] - x[i]) for i in (rng.integers(0, n, n) for _ in range(5000))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    se = lambda p: np.sqrt(p * (1 - p) / n)  # noqa: E731

    print(f"짝지은 에피소드 {n} 개 (기준만 {len(a) - n}, 대상만 {len(b) - n} 개는 제외)\n")
    print("| 조건 | 성공률 | 표준오차 |\n|---|---:|---:|")
    print(f"| {args.base.name} | {100 * x.mean():.1f}% | {100 * se(x.mean()):.1f} |")
    print(f"| {args.other.name} | {100 * y.mean():.1f}% | {100 * se(y.mean()):.1f} |")
    print(f"\n차이 {100 * (y.mean() - x.mean()):+.1f}%p (짝지은 부트스트랩 95% 구간 {100 * lo:+.1f} ~ {100 * hi:+.1f})")
    print(f"한쪽만 성공한 장면: 기준만 {only_a}, 대상만 {only_b} -> McNemar 정확 검정 p = {mcnemar_exact(only_a, only_b):.3f}")
    for run in (args.base, args.other):
        d, m = drift_stats(run)
        if d is not None:
            print(f"{run.name}: 에피소드 끝 ‖ΔW‖/‖W‖ 평균 {100 * d:.2f}% ({m} 에피소드)")

    print("\n| 태스크 | " + f"{args.base.name} | {args.other.name} | 차이 |\n|---|---:|---:|---:|")
    for task in sorted({k[0] for k in keys}):
        ks = [i for i, k in enumerate(keys) if k[0] == task]
        print(f"| {task} | {100 * x[ks].mean():.0f}% | {100 * y[ks].mean():.0f}% | {100 * (y[ks].mean() - x[ks].mean()):+.0f} |")


if __name__ == "__main__":
    main()
