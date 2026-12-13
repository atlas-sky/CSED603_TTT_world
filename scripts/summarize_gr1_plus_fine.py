"""GR1-Plus 세분화 스윕 결과 집계: 스윕 x 값마다 성공률, 같은 장면 시드의 clean 성공률(짝).

    python scripts/summarize_gr1_plus_fine.py --run results/seungjoo/<fine_run> \
        --clean-run results/seungjoo/<원래 평가 run>

clean 기준선은 원래 평가의 clean 240 에피소드를 쓴다 (세분화 변형의 장면 시드는 모두 그중 하나).
출력: <run>/fine_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--clean-run", required=True)
    args = ap.parse_args()
    from ttt.envs.gr1_plus_results import job_variants, load
    from ttt.paths import SEUNGJOO_DATASETS

    base = [json.loads(l) for l in open(SEUNGJOO_DATASETS / "robocasa_gr1_plus" / "variants.jsonl")]
    fine = [json.loads(l) for l in open(SEUNGJOO_DATASETS / "robocasa_gr1_plus_fine" / "variants.jsonl")]
    meta = json.loads((SEUNGJOO_DATASETS / "robocasa_gr1_plus_fine" / "benchmark.json").read_text())

    clean_res = load(Path(args.clean_run), job_variants(base))
    bid = {v["id"]: v for v in base}
    clean_by_seed = {bid[v]["scene_seed"]: x["result"]["success"] for v, x in clean_res.items()
                     if bid[v]["category"] == "clean"}
    res = load(Path(args.run), job_variants(fine))
    fid = {v["id"]: v for v in fine}

    cs = list(clean_by_seed.values())
    p0 = float(np.mean(cs)) if cs else None
    out = {"n_results": len(res), "n_variants": len(fine),
           "clean": {"sr": 100 * p0 if p0 is not None else None,
                     "se": 100 * float(np.sqrt(p0 * (1 - p0) / len(cs))) if cs else None, "n": len(cs)},
           "sweeps": {}}
    for cat, spec in meta["sweeps"].items():
        cells = []
        for x in spec["values"]:
            vs = [v for v in fid if fid[v]["category"] == cat and fid[v]["sweep_value"] == x]
            got = [res[v]["result"]["success"] for v in vs if v in res]
            twin = [clean_by_seed[fid[v]["scene_seed"]] for v in vs if v in res and fid[v]["scene_seed"] in clean_by_seed]
            if got:
                p = float(np.mean(got))
                cells.append({"value": x, "sr": 100 * p, "se": 100 * float(np.sqrt(p * (1 - p) / len(got))),
                              "n": len(got), "paired_clean_sr": 100 * float(np.mean(twin)) if twin else None})
            else:
                cells.append({"value": x, "sr": None, "se": None, "n": 0, "paired_clean_sr": None})
        out["sweeps"][cat] = {"axis": spec["axis"], "param": spec["param"], "cells": cells}
    Path(args.run, "fine_summary.json").write_text(json.dumps(out, indent=1))
    print(f"results {len(res)}/{len(fine)}  clean {out['clean']['sr']:.1f}% (n={len(cs)})")
    for cat, s in out["sweeps"].items():
        print(f"{cat:22s} " + "  ".join(f"{c['value']}:{'—' if c['sr'] is None else f'{c[chr(115)+chr(114)]:.0f}'}({c['n']})"
                                        for c in s["cells"]))


if __name__ == "__main__":
    main()
