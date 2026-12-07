#!/usr/bin/env bash
# results/ruler_inplace_ttt/<모델>/<길이>/<타임스탬프>/results/*/*.json 을 모아 RULER 평균(13 태스크 평균)을 논문 Table 1 과 나란히 놓는다.
#   bash scripts/ruler/summarize_ruler.sh [WORK_DIR]
set -uo pipefail
REPO=${REPO:-/workspace/robolab/TTT_world}
WORK=${1:-$REPO/results/ruler_inplace_ttt}
"$REPO/envs/miniforge/bin/python" - "$WORK" <<'PY'
import glob, json, os, sys
work = sys.argv[1]
LENS = ["4k", "8k", "16k", "32k", "64k", "128k"]
PAPER = {  # arXiv 2604.06169 Table 1
    "paper: Qwen3-4B (Instruct)": [95.1, 93.6, 91.0, 87.8, 77.8, 66.0],
    "paper: Baseline":            [96.6, 94.1, 92.1, 88.7, 74.3, 74.8],
    "paper: In-Place TTT":        [96.1, 95.6, 92.7, 89.3, 78.7, 77.0],
}
rows = {}
for model in sorted(os.listdir(work)):
    for ln in LENS:
        # 태스크 단위로 나눠 돌린 실행(128k)도 있으므로 모든 실행의 태스크 결과를 합친다 — 같은 태스크는 가장 최근 실행이 이긴다
        js = sorted(glob.glob(f"{work}/{model}/{ln}/*/results/*/*.json"))
        if not js:
            continue
        latest = {os.path.basename(f): f for f in js}   # 타임스탬프 디렉터리 순으로 정렬되어 있어 뒤의 것이 덮어쓴다
        scores = [json.load(open(f))["score"] for f in latest.values()]
        if len(scores) == 13:
            rows.setdefault(model, {})[ln] = sum(scores) / 13
        else:
            rows.setdefault(model, {})[ln] = f"{len(scores)}/13"
print(f"  {'model':40}" + "".join(f"{l:>8}" for l in LENS))
for name, vals in PAPER.items():
    print(f"  {name:40}" + "".join(f"{v:8.1f}" for v in vals))
for model, d in rows.items():
    cells = [d.get(l) for l in LENS]
    print(f"  {model:40}" + "".join(f"{c:8.1f}" if isinstance(c, float) else f"{(c or '-'):>8}" for c in cells))
PY
