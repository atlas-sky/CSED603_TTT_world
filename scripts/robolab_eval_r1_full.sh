#!/usr/bin/env bash
# R1 전체 재현: scripts/tasks.txt 24 태스크 x N 에피소드. GPU 당 SLOTS_PER_GPU 개 슬롯(서버 18.6GB, 48GB 카드에 2개)으로
# 태스크를 슬롯에 라운드로빈 배분하고, 슬롯마다 자기 몫을 순차 실행한다.
#
#   GPUS="4 5 6 7" SLOTS_PER_GPU=2 N_EPISODES=51 bash scripts/robolab_eval_r1_full.sh
set -uo pipefail
REPO=${REPO:-/workspace/robolab/TTT_world}
GPUS=(${GPUS:-4 5 6 7})
SLOTS_PER_GPU=${SLOTS_PER_GPU:-2}
N_EPISODES=${N_EPISODES:-51}
BASE_PORT=${BASE_PORT:-5700}
RUN=$(realpath -m "${RUN:-$REPO/results/r1_full_$(date +%Y%m%d_%H%M%S)}")   # one_task 가 cd 하므로 절대경로
mkdir -p "$RUN" "$REPO/logs"

mapfile -t TASKS < "$REPO/scripts/tasks.txt"
NSLOT=$(( ${#GPUS[@]} * SLOTS_PER_GPU ))

run_slot() {
  local s=$1 gpu=${GPUS[$(( $1 % ${#GPUS[@]} ))]} port=$((BASE_PORT + $1))
  for ((t = s; t < ${#TASKS[@]}; t += NSLOT)); do
    local task=${TASKS[$t]}
    local short=$(basename "$task" | sed 's/_GR1ArmsAndWaistFourierHands_Env//')
    [ -f "$RUN/$short/sim.log" ] && grep -q 'Success rate' "$RUN/$short/sim.log" && continue   # 재실행 시 완료분 건너뜀
    echo "[slot $s gpu $gpu port $port] $(date +%T) start $short"
    GPU=$gpu PORT=$port N_EPISODES=$N_EPISODES ENV_NAME=$task OUT=$RUN/$short \
      bash "$REPO/scripts/robolab_eval_one_task.sh" > "$REPO/logs/task-${short}.out" 2>&1
    echo "[slot $s] $(date +%T) done  $short: $(grep -m1 -oE 'Success rate: [0-9.]+' "$RUN/$short/sim.log")"
  done
}

echo "== $RUN  (${#TASKS[@]} tasks, $NSLOT slots, $N_EPISODES episodes)"
for ((s = 0; s < NSLOT; s++)); do
  run_slot $s &
  sleep 60   # 서버 로딩(디스크 읽기)이 한꺼번에 몰리지 않게
done
wait
echo "== 완료 $RUN"
bash "$REPO/scripts/summarize_r1.sh" "$RUN"
