#!/usr/bin/env bash
# GR1-Plus 섭동 범주마다 frozen 과 TTT 를 closed-loop 로 짝지어 돌린다 (final 5.1).
#   범주 하나 = 24 태스크 x 10 변형(5 수준 x 2), frozen 은 GPUS_A, TTT 는 GPUS_B 에서 동시에.
#   두 조건 모두 experiments/ttt_policy_server.py (frozen 은 --config 없음), 쿼리마다 16 스텝 실행.
#   이미 저장된 에피소드는 건너뛰므로 중단 후 같은 명령으로 이어 돌린다.
#
#   REPO=$PWD bash scripts/run_gr1p_closed_loop.sh
#   SELECTORS="camera noise" CONFIG=id:vit:all:3e-4 RUN=gr1p_cl bash scripts/run_gr1p_closed_loop.sh
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
RUN=${RUN:-gr1p_cl}
CONFIG=${CONFIG:-id:vit:all:3e-4}
SELECTORS=(${SELECTORS:-clean camera noise light robot_init language background layout})
GPUS_A=${GPUS_A:-0 1 2 3}
GPUS_B=${GPUS_B:-4 5 6 7}
EPISODES=${EPISODES:-0:10}
OUT=$REPO/results/$RUN
mkdir -p "$OUT" "$REPO/logs"

for sel in "${SELECTORS[@]}"; do
  echo "######## $(date '+%F %T') $sel"
  REPO=$REPO OUT=$OUT/${sel}_frozen SERVER=ttt GR1_PLUS=$sel GPUS="$GPUS_A" SLOTS_PER_GPU=1 \
    BASE_PORT=5800 EPISODES=$EPISODES bash "$REPO/scripts/collect_rollouts.sh" &
  sleep 10
  REPO=$REPO OUT=$OUT/${sel}_ttt SERVER=ttt CONFIG=$CONFIG GR1_PLUS=$sel GPUS="$GPUS_B" SLOTS_PER_GPU=1 \
    BASE_PORT=5900 EPISODES=$EPISODES bash "$REPO/scripts/collect_rollouts.sh" &
  wait
  "$REPO/envs/miniforge/envs/ttt-world/bin/python" "$REPO/scripts/summarize_closed_loop.py" \
    "$OUT/${sel}_frozen" "$OUT/${sel}_ttt" > "$OUT/${sel}_summary.md" 2>&1
  head -12 "$OUT/${sel}_summary.md"
done
echo "######## $(date '+%F %T') 끝"
