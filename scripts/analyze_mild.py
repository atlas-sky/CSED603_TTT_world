"""2026-12-14 약~중 강도 교란 실험: frozen vs all_id (§5.1 TTT) 를 교란 세부 유형 · 수준별로 짝 비교.

  python scripts/analyze_mild.py            # results/u/{frozen,all_id}__{mcam,mnoise}__t*/episodes/*.jsonl
변형 id = <task>__<sub>__L<n>__<k>. 같은 변형 id 끼리 짝 (같은 장면 seed · 같은 첫 노이즈).
"""

import collections
import glob
import json
from math import comb


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(cond, fam):
    out = {}
    for f in glob.glob(f"results/u/{cond}__{fam}__t*/episodes/*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if r.get("result"):
                out[r["variant"]] = bool(r["success"])
    return out


def row(name, keys, fz, tt):
    if not keys:
        return
    a = sum(fz[k] for k in keys) / len(keys) * 100
    b = sum(tt[k] for k in keys) / len(keys) * 100
    oc = sum(tt[k] and not fz[k] for k in keys)
    ob = sum(fz[k] and not tt[k] for k in keys)
    print(f"{name:28s} {len(keys):4d} {a:6.1f} {b:6.1f} {b - a:+6.1f} {ob:4d} {oc:4d} {mcnemar_p(oc, ob):6.3f}")


for fam in ("mcam", "mnoise"):
    fz, tt = load("frozen", fam), load("all_id", fam)
    keys = sorted(set(fz) & set(tt))
    print(f"\n== {fam}  (n, frozen%, ttt%, diff, only_frozen, only_ttt, p)")
    row("ALL", keys, fz, tt)
    by_sub, by_cell = collections.defaultdict(list), collections.defaultdict(list)
    for k in keys:
        _, sub, lvl, _ = k.split("__")
        by_sub[sub].append(k)
        by_cell[(sub, lvl)].append(k)
    for s in sorted(by_sub):
        row(s, by_sub[s], fz, tt)
    for c in sorted(by_cell):
        row(f"  {c[0]} {c[1]}", by_cell[c], fz, tt)
