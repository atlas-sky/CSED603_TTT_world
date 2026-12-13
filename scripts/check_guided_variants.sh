#!/usr/bin/env bash
# §5.2 서버의 모든 비교군 옵션을 1 에피소드씩 돌려 죽지 않는지 확인한다 (GPU 당 2 개 동시, 두 번에 나눠).
#   bash scripts/check_guided_variants.sh
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ROOT=${ROOT:-results/guided_check}
TASK=${TASK:-PnPCanToDrawerClose}
cd "$REPO"
NAMES=(frozen fixed0 random guided uniform distractor fixed0_gate all_fd guided_id guided_noise)
ARGS=("--select none" "--select fixed:0 --tokens none" "--select random --tokens none"
      "--select guided --tokens instruction" "--select guided --tokens uniform" "--select guided --tokens distractor"
      "--select fixed:0 --tokens instruction --gate" "--select all --tokens none"
      "--select guided --tokens instruction --target id" "--select guided --tokens instruction")
run() {
  local i=$1 gpu=$2 extra=()
  [ "${NAMES[$i]}" = guided_noise ] && extra=(GR1_PLUS=noise_L3) || extra=(SHIFT=camera)
  env "${extra[@]}" OUT="$ROOT/${NAMES[$i]}" SERVER=guided GPUS=$gpu SLOTS_PER_GPU=1 BASE_PORT=$((6300 + 10 * i)) \
    EPISODES=0:1 ONLY_TASKS="$TASK" GUIDED_ARGS="${ARGS[$i]}" bash scripts/collect_rollouts.sh > "logs/check_${NAMES[$i]}.out" 2>&1
}
for wave in "0 1 2 3 4 5 6 7" "8 9"; do
  for i in $wave; do run "$i" $(( i % 4 )) & sleep 5; done
  wait
done
echo done
