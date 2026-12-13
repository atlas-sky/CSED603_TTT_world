"""§5.2 본 실험 추가 집계: GR1-Plus 강도별 성공률, 교란 3 환경 합산 짝 비교, guided 서버 통계.

  python scripts/analyze_g52_extra.py [results/g52]
GR1-Plus 에피소드 번호 e (0–9) 는 변형 순서이고 강도 L = e // 2 + 1 이다 (episodes/*.jsonl 로 확인).
"""

import collections
import glob
import json
import sys
from math import comb

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/g52"
CONDS = ["frozen", "guided", "fixed1", "fixed1gate", "random", "uniform", "distractor", "guidedfd", "all_id"]
PERTURBED = ("vscam", "gpcam", "gpnoise")


def succ(shift, cond):
    out = {}
    for f in glob.glob(f"{ROOT}/{shift}/{cond}/*/ep*.npz"):
        if f.endswith(".tmp.npz"):
            continue
        t, e = f.split("/")[-2], int(f.split("/")[-1][2:5])
        out[(t, e)] = bool(np.load(f)["success"].any())
    return out


def mcnemar(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


print("== GR1-Plus 강도별 성공률 % (그룹당 태스크 24 x 변형 수)")
for sh in ("gpcam", "gpnoise"):
    for grp, lv in (("L1-2", (0, 1, 2, 3)), ("L3", (4, 5)), ("L4-5", (6, 7, 8, 9))):
        cells = []
        for c in CONDS:
            s = succ(sh, c)
            v = [s[k] for k in s if k[1] in lv]
            cells.append(f"{c}={100 * np.mean(v):4.1f}")
        print(f"  {sh:8s} {grp:5s} " + "  ".join(cells))

print("\n== 교란 3 환경 합산 (vscam + gpcam + gpnoise), frozen 과 짝 비교")
base = {(sh,) + k: v for sh in PERTURBED for k, v in succ(sh, "frozen").items()}
for c in CONDS[1:]:
    cur = {(sh,) + k: v for sh in PERTURBED for k, v in succ(sh, c).items()}
    ks = [k for k in cur if k in base]
    a = sum(cur[k] and not base[k] for k in ks)
    b = sum(base[k] and not cur[k] for k in ks)
    mc, mb = np.mean([cur[k] for k in ks]), np.mean([base[k] for k in ks])
    print(f"  {c:11s} n={len(ks)}  {100 * mc:5.1f}% vs {100 * mb:5.1f}%  diff {100 * (mc - mb):+5.1f}pp  "
          f"only_c={a} only_frozen={b} p={mcnemar(a, b):.3f}")

print("\n== guided 서버 통계 (쿼리 비율 %)")
for sh in PERTURBED + ("gpclean",):
    rows = [json.loads(line) for f in glob.glob(f"{ROOT}/{sh}/guided/server_slot*.jsonl") for line in open(f)]
    rows = [r for r in rows if r.get("k", 0) > 0]
    n = len(rows)
    ch = collections.Counter(str(r.get("chosen")) for r in rows)
    sk = collections.Counter(str(r.get("skipped")) for r in rows)
    sec = np.mean([r["sec"] for r in rows])
    chosen = {k: round(100 * v / n, 1) for k, v in sorted(ch.items())}
    skipped = {k: round(100 * v / n, 1) for k, v in sk.items() if k != "None"}
    print(f"  {sh:8s} queries={n} sec/q={sec:.2f} chosen={chosen} skipped={skipped}")
