#!/usr/bin/env bash
# 배열 잡 결과를 논문 수치(TABLE VI, LDA 열)와 나란히 놓는다.
#   사용법: bash scripts/summarize_robocasa_eval.sh <ARRAY_JOB_ID>
set -uo pipefail
JOB=${1:?ARRAY_JOB_ID 를 넘겨라}
RES=/home/khj20343/TTT_world/results/rc_eval_${JOB}
python3 - "$RES" <<'PY'
import sys, re, pathlib
res = pathlib.Path(sys.argv[1])
# arXiv 2602.12215 TABLE VI 의 LDA 열 (%)
PAPER = {
 "PnPBottleToCabinetClose":76, "PnPCanToDrawerClose":71, "PnPCupToDrawerClose":41,
 "PnPMilkToMicrowaveClose":52, "PnPPotatoToMicrowaveClose":41, "PnPWineToCabinetClose":57,
 "PosttrainPnPNovelFromCuttingboardToBasketSplitA":65, "PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA":69,
 "PosttrainPnPNovelFromCuttingboardToPanSplitA":75, "PosttrainPnPNovelFromCuttingboardToPotSplitA":61,
 "PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA":51, "PosttrainPnPNovelFromPlacematToBasketSplitA":53,
 "PosttrainPnPNovelFromPlacematToBowlSplitA":55, "PosttrainPnPNovelFromPlacematToPlateSplitA":59,
 "PosttrainPnPNovelFromPlacematToTieredshelfSplitA":24, "PosttrainPnPNovelFromPlateToBowlSplitA":53,
 "PosttrainPnPNovelFromPlateToCardboardboxSplitA":43, "PosttrainPnPNovelFromPlateToPanSplitA":55,
 "PosttrainPnPNovelFromPlateToPlateSplitA":61, "PosttrainPnPNovelFromTrayToCardboardboxSplitA":65,
 "PosttrainPnPNovelFromTrayToPlateSplitA":63, "PosttrainPnPNovelFromTrayToPotSplitA":55,
 "PosttrainPnPNovelFromTrayToTieredbasketSplitA":51, "PosttrainPnPNovelFromTrayToTieredshelfSplitA":33,
}
rows, missing = [], []
for name, paper in sorted(PAPER.items()):
    log = res / f"{name}_GR1ArmsAndWaistFourierHands_Env" / "sim.log"
    if not log.exists():
        missing.append(name); continue
    m = re.findall(r"Success rate:\s*([0-9.]+)", log.read_text(errors="ignore"))
    if not m:
        missing.append(name); continue
    rows.append((name, float(m[-1]) * 100, paper))

print(f"{'task':56} {'ours':>7} {'paper':>7} {'diff':>7}")
for n, ours, paper in rows:
    print(f"  {n[:54]:54} {ours:6.1f} {paper:7.1f} {ours-paper:+7.1f}")
if rows:
    o = sum(r[1] for r in rows)/len(rows); p = sum(r[2] for r in rows)/len(rows)
    print(f"\n  {'평균 ('+str(len(rows))+' tasks)':54} {o:6.1f} {p:7.1f} {o-p:+7.1f}")
    print(f"  논문 전체 평균(24 tasks): 55.4")
if missing:
    print(f"\n  결과 없음 {len(missing)}개: {', '.join(m[:40] for m in missing[:5])}{' ...' if len(missing)>5 else ''}")
PY
