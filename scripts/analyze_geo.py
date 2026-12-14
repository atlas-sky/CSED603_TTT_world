"""2026-12-14 시점·기하 세분화 실험 집계.

  python scripts/analyze_geo.py
  1) nx_* (새 축 4종) frozen 강도 스윕: 수준별 frozen 성공률 (clean 47.5%, 목표 ≈30% 수준 고르기용)
  2) gc_* (카메라 5종 × 약/중/강) frozen vs all_id 짝 비교: 전체, 강도별, 세부 유형별, 칸별
변형 id = <task>__<category>__L<n>__<k>, 같은 변형 id 끼리 짝.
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


def load(cond, cat):
    out = {}
    for f in glob.glob(f"results/u/{cond}__{cat}__t*/episodes/*.jsonl"):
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
    print(f"{name:26s} {len(keys):4d} {a:6.1f} {b:6.1f} {b - a:+6.1f} {ob:4d} {oc:4d} {mcnemar_p(oc, ob):6.3f}")


print("== 새 축 frozen 강도 스윕 (n, frozen%)")
for cat in ("nx_roll", "nx_tx", "nx_ty", "nx_lens"):
    fz = load("frozen", cat)
    by = collections.defaultdict(list)
    for k, s in fz.items():
        by[k.split("__")[2]].append(s)
    print(f"{cat:10s}", "  ".join(f"{l}:{100 * sum(v) / len(v):5.1f}({len(v)})" for l, v in sorted(by.items())))

CATS = ("gc_azimuth", "gc_elevation", "gc_yaw", "gc_pitch", "gc_fov")
fz, tt = {}, {}
for c in CATS:
    fz.update(load("frozen", c))
    tt.update(load("all_id", c))
keys = sorted(set(fz) & set(tt))
print("\n== 카메라 5종 × 약/중/강  (n, frozen%, ttt%, diff, only_frozen, only_ttt, p)")
row("ALL", keys, fz, tt)
by_lvl, by_sub, by_cell = (collections.defaultdict(list) for _ in range(3))
for k in keys:
    _, sub, lvl, _ = k.split("__")
    by_lvl[lvl].append(k)
    by_sub[sub].append(k)
    by_cell[(sub, lvl)].append(k)
for l in sorted(by_lvl):
    row({"L1": "L1 약", "L2": "L2 중", "L3": "L3 강"}.get(l, l), by_lvl[l], fz, tt)
for s in CATS:
    row(s, by_sub[s], fz, tt)
for c in sorted(by_cell):
    row(f"  {c[0]} {c[1]}", by_cell[c], fz, tt)

# 3) 2단계: 새 축 4종(nm_*) frozen vs all_id (make_gr1_plus_geo2.py)
NM = ("nm_roll", "nm_tx", "nm_ty", "nm_lens")
fz2, tt2 = {}, {}
for c in NM:
    fz2.update(load("frozen", c))
    tt2.update(load("all_id", c))
keys2 = sorted(set(fz2) & set(tt2))
if keys2:
    print("\n== 새 축 4종 (2단계)  (n, frozen%, ttt%, diff, only_frozen, only_ttt, p)")
    row("ALL", keys2, fz2, tt2)
    by_sub2, by_cell2 = collections.defaultdict(list), collections.defaultdict(list)
    for k in keys2:
        _, sub, lvl, _ = k.split("__")
        by_sub2[sub].append(k)
        by_cell2[(sub, lvl)].append(k)
    for s in NM:
        row(s, by_sub2[s], fz2, tt2)
    for c in sorted(by_cell2):
        row(f"  {c[0]} {c[1]}", by_cell2[c], fz2, tt2)
