"""GR1-Plus 평가 결과 집계: 축별·수준별·하위유형별 성공률과 clean 대비 하락.

    python scripts/summarize_gr1_plus.py --run results/seungjoo/<run_id>

입력: <run>/episodes/*.jsonl 의 result 줄 (ttt/envs/gr1_plus.py 가 남김), 변형 정의는 GR1_PLUS_ROOT.
출력: <run>/summary.json, <run>/summary.md
ΔSR = (같은 장면 시드의 clean 변형 성공률) - (섭동 변형 성공률). 표준오차는 이항 sqrt(p(1-p)/n).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
AXES = ("camera", "robot_init", "language", "light", "background", "noise", "layout")


def sr(xs):
    xs = list(xs)
    if not xs:
        return None, None, 0
    p = float(np.mean(xs))
    return 100 * p, 100 * float(np.sqrt(p * (1 - p) / len(xs))), len(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    from ttt.paths import GR1_PLUS_ROOT
    run = Path(args.run)
    variants = {json.loads(l)["id"]: json.loads(l) for l in open(GR1_PLUS_ROOT / "variants.jsonl")}
    from ttt.envs.gr1_plus_results import job_variants, load
    loaded = load(run, job_variants(list(variants.values())))      # 완료된 시도만 (끊긴 시도는 제외)
    succ = {vid: bool(x["result"]["success"]) for vid, x in loaded.items()}
    clean_by_seed = {variants[v]["scene_seed"]: s for v, s in succ.items() if variants[v]["category"] == "clean"}

    def sub(v):
        p = variants[v]["params"]
        return p.get("subtype") or p.get("type") or "-"

    out = {"n_results": len(succ), "n_variants": len(variants)}
    c = sr(s for v, s in succ.items() if variants[v]["category"] == "clean")
    out["clean"] = {"sr": c[0], "se": c[1], "n": c[2]}
    out["axes"] = {}
    for axis in AXES:
        vs = [v for v in succ if variants[v]["category"] == axis]
        a = sr(succ[v] for v in vs)
        twins = [clean_by_seed[variants[v]["scene_seed"]] for v in vs if variants[v]["scene_seed"] in clean_by_seed]
        t = sr(twins)
        ent = {"sr": a[0], "se": a[1], "n": a[2], "paired_clean_sr": t[0], "paired_n": t[2],
               "drop": (t[0] - a[0]) if a[0] is not None and t[0] is not None else None,
               "levels": {}, "subtypes": {}}
        for L in range(1, 6):
            x = sr(succ[v] for v in vs if variants[v]["level"] == L)
            ent["levels"][L] = {"sr": x[0], "se": x[1], "n": x[2]}
        for st in sorted({sub(v) for v in vs}):
            x = sr(succ[v] for v in vs if sub(v) == st)
            ent["subtypes"][st] = {"sr": x[0], "se": x[1], "n": x[2]}
        out["axes"][axis] = ent
    pert = [succ[v] for v in succ if variants[v]["category"] in AXES]
    tot = sr(pert)
    out["total"] = {"sr": tot[0], "se": tot[1], "n": tot[2]}
    per_task = defaultdict(dict)
    for v, s in succ.items():
        per_task[variants[v]["env_name"]].setdefault(variants[v]["category"], []).append(s)
    out["per_task"] = {t: {k: round(100 * float(np.mean(x)), 1) for k, x in d.items()} for t, d in per_task.items()}
    (run / "summary.json").write_text(json.dumps(out, indent=1))

    f = lambda x: "—" if x is None else f"{x:.1f}"  # noqa: E731
    lines = [f"results: {len(succ)}/{len(variants)} variants", "",
             "| | Original | " + " | ".join(AXES) + " | Total |", "|---" * (len(AXES) + 3) + "|",
             "| SR | " + f(out["clean"]["sr"]) + " | " + " | ".join(f(out["axes"][a]["sr"]) for a in AXES)
             + " | " + f(out["total"]["sr"]) + " |",
             "| ΔSR vs paired clean | | " + " | ".join(f(out["axes"][a]["drop"]) for a in AXES) + " | |", ""]
    lines += ["| axis | L1 | L2 | L3 | L4 | L5 |", "|---|---|---|---|---|---|"]
    for a in AXES:
        lines.append(f"| {a} | " + " | ".join(f(out["axes"][a]["levels"][L]["sr"]) for L in range(1, 6)) + " |")
    (run / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
