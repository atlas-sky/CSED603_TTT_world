#!/usr/bin/env bash
# GR1-Plus closed-loop TTT 의 학습률 η 만 바꿔 TTT 만 다시 돌린다. frozen 은 run_gr1p_closed_loop.sh 의 결과
# ($OUT/<범주>_frozen) 를 그대로 짝으로 쓴다 — 같은 변형 · 같은 장면 seed · 같은 샘플링 seed 라 첫 청크까지 같다.
#   범주마다 LR_A 는 GPUS_A, LR_B 는 GPUS_B 에서 동시에. 이미 저장된 에피소드는 건너뛴다.
#   η 는 모든 범주에 같은 값을 쓴다 (범주별로 고르지 않는다, docs/gr1p_closed_loop_results.md §6.2).
#
#   REPO=$PWD bash scripts/run_gr1p_lr_sweep.sh > logs/gr1p_lr_sweep.log 2>&1
#   LR_A=1e-3 LR_B=3e-3 SELECTORS="camera noise clean" bash scripts/run_gr1p_lr_sweep.sh
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
RUN=${RUN:-gr1p_cl}
BASE=${BASE:-id:vit:all}
LR_A=${LR_A:-1e-3}
LR_B=${LR_B:-3e-3}
SELECTORS=(${SELECTORS:-camera noise clean light robot_init language background layout})
GPUS_A=${GPUS_A:-0 1 2 3}
GPUS_B=${GPUS_B:-4 5 6 7}
EPISODES=${EPISODES:-0:10}
OUT=$REPO/results/$RUN
PY=$REPO/envs/miniforge/envs/ttt-world/bin/python
mkdir -p "$OUT" "$REPO/logs"

for sel in "${SELECTORS[@]}"; do
  [ -d "$OUT/${sel}_frozen" ] || { echo "!! $OUT/${sel}_frozen 없음 — run_gr1p_closed_loop.sh 먼저"; continue; }
  echo "######## $(date '+%F %T') $sel  (lr $LR_A on $GPUS_A | lr $LR_B on $GPUS_B)"
  REPO=$REPO OUT=$OUT/${sel}_ttt_lr$LR_A SERVER=ttt CONFIG=$BASE:$LR_A GR1_PLUS=$sel GPUS="$GPUS_A" SLOTS_PER_GPU=1 \
    BASE_PORT=5800 EPISODES=$EPISODES bash "$REPO/scripts/collect_rollouts.sh" &
  sleep 10
  REPO=$REPO OUT=$OUT/${sel}_ttt_lr$LR_B SERVER=ttt CONFIG=$BASE:$LR_B GR1_PLUS=$sel GPUS="$GPUS_B" SLOTS_PER_GPU=1 \
    BASE_PORT=5900 EPISODES=$EPISODES bash "$REPO/scripts/collect_rollouts.sh" &
  wait
  for lr in $LR_A $LR_B; do
    "$PY" "$REPO/scripts/summarize_closed_loop.py" "$OUT/${sel}_frozen" "$OUT/${sel}_ttt_lr$lr" \
      > "$OUT/${sel}_lr${lr}_summary.md" 2>&1
    echo "-- $sel lr=$lr"; head -10 "$OUT/${sel}_lr${lr}_summary.md"
  done
done
echo "######## $(date '+%F %T') 끝"
