"""GR1-Plus closed-loop frozen vs TTT 결과를 범주 · 교란 강도 · 세부 유형별로 나누고, TTT 서버의 갱신 기록(id loss)을 요약한다.

    python scripts/analyze_gr1p_closed_loop.py [results/gr1p_cl]

입력: <root>/<cat>_{frozen,ttt}/<task>/ep*.npz (variant, success), <cat>_ttt/episodes/*.jsonl (교란 메타),
      <cat>_ttt/server_slot*.jsonl (청크별 upd_loss, gnorm). 짝은 variant id 로 맞춘다.
"""

from __future__ import annotations

import collections as C
import glob
import json
import sys

import numpy as np
from scipy.stats import binomtest

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/gr1p_cl"
CATS = ["clean", "camera", "noise", "light", "robot_init", "language", "background", "layout"]


def succ(d):
    out = {}
    for f in glob.glob(f"{ROOT}/{d}/*/ep*.npz"):
        z = np.load(f)
        out[str(z["variant"])] = bool(z["success"].any())
    return out


def meta(cat):
    m = {}
    for f in glob.glob(f"{ROOT}/{cat}_ttt/episodes/*.jsonl"):
        for line in open(f):
            j = json.loads(line)
            if "result" in j:
                continue
            sub = (j.get("camera") or j.get("light") or {}).get("subtype") or (j.get("noise") or {}).get("type") or "-"
            m[j["variant"]] = (j["level"], sub)
    return m


def losses(cat):
    out = C.defaultdict(dict)
    for f in glob.glob(f"{ROOT}/{cat}_ttt/server_slot*.jsonl"):
        for line in open(f):
            j = json.loads(line)
            if "upd_loss" in j:
                out[j["key"]][j["k"]] = (j["upd_loss"], j["gnorm"])
    return out


def mcnemar(pairs):
    fo = sum(a and not b for a, b in pairs)
    to = sum(b and not a for a, b in pairs)
    return fo, to, (binomtest(to, fo + to).pvalue if fo + to else 1.0)


def group_line(pairs_by_key):
    cells = []
    for key, v in sorted(pairs_by_key.items()):
        f, t = sum(p[0] for p in v), sum(p[1] for p in v)
        cells.append(f"{key}: F {f}/{len(v)} T {t}/{len(v)} ({100 * (t - f) / len(v):+.0f})")
    return " | ".join(cells)


clean_f = np.mean(list(succ("clean_frozen").values()))
pooled = []
for cat in CATS:
    a, b = succ(f"{cat}_frozen"), succ(f"{cat}_ttt")
    keys = sorted(set(a) & set(b))
    if not keys:
        continue
    pairs = [(a[k], b[k]) for k in keys]
    if cat != "clean":
        pooled += pairs
    fo, to, p = mcnemar(pairs)
    n = len(keys)
    fr, tr = np.mean([x[0] for x in pairs]), np.mean([x[1] for x in pairs])
    se = np.sqrt(fo + to) / n
    print(f"\n### {cat}: n={n} frozen {100 * fr:.1f}% ttt {100 * tr:.1f}% diff {100 * (tr - fr):+.1f}pp | "
          f"f-only {fo} t-only {to} p={p:.3f} | drop vs clean frozen {100 * (clean_f - fr):+.1f}pp | "
          f"paired SE {100 * se:.1f}pp MDE~{280 * se:.1f}pp")
    m = meta(cat)
    for name, idx in (("level", 0), ("subtype", 1)):
        g = C.defaultdict(list)
        for k in keys:
            g[m[k][idx]].append((a[k], b[k]))
        if len(g) > 1:
            print(f"  {name}: {group_line(g)}")
    L = losses(cat)
    ks = [k for k in keys if k in L]
    if not ks:
        continue
    chunk = np.concatenate([[v[0] for v in L[k].values()] for k in ks])
    early = np.mean([np.mean([L[k][j][0] for j in range(1, 6) if j in L[k]]) for k in ks])
    bins = [np.mean([L[k][j][0] for k in ks for j in range(lo, hi + 1) if j in L[k]]) for lo, hi in ((1, 9), (10, 24), (25, 44))]
    ep_mean = {k: np.mean([v[0] for v in L[k].values()]) for k in ks}
    s = np.sort(chunk)[::-1]
    gn = np.concatenate([[v[1] for v in L[k].values()] for k in ks])
    print(f"  id loss: early(k1-5) {early:.4f} | chunk median {np.median(chunk):.4f} p90 {np.percentile(chunk, 90):.4f} "
          f"max/median {chunk.max() / np.median(chunk):.0f}x | top10% chunks carry {100 * s[: len(s) // 10].sum() / s.sum():.0f}% | "
          f"gnorm p5-p95 {np.percentile(gn, 5):.4f}-{np.percentile(gn, 95):.4f}")
    print(f"  id loss by chunk 1-9 / 10-24 / 25-44: {bins[0]:.4f} / {bins[1]:.4f} / {bins[2]:.4f} | "
          f"ttt success {np.mean([ep_mean[k] for k in ks if b[k]]):.4f} vs fail {np.mean([ep_mean[k] for k in ks if not b[k]]):.4f}")

fo, to, p = mcnemar(pooled)
print(f"\n### pooled perturbations: n={len(pooled)} frozen {sum(x[0] for x in pooled)} ttt {sum(x[1] for x in pooled)} "
      f"f-only {fo} t-only {to} p={p:.3f}")
