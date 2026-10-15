#!/usr/bin/env bash
# scripts/tasks.txt 의 앞 N 개 태스크를 GPU 하나에 하나씩 병렬로 평가한다 (eval_all_tasks.sbatch 의 SLURM 없는 판).
#
#   docker exec -e GPUS="0 1 2 3 5 6" -e N_TASKS=6 robolab bash /workspace/robolab/TTT_world/scripts/robolab_eval_tasks.sh
set -uo pipefail
REPO=${REPO:-/workspace/robolab/TTT_world}   # 배포 이미지에서는 /workspace/TTT_world
GPUS=(${GPUS:-0 1 2 3 5 6})
N_TASKS=${N_TASKS:-6}
N_EPISODES=${N_EPISODES:-50}       # docs/tables/reproduction.tex 와 같은 50
RUN=${RUN:-$REPO/results/r1_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$RUN" "$REPO/logs"

mapfile -t TASKS < <(head -n "$N_TASKS" "$REPO/scripts/tasks.txt")
i=0; pids=()
for task in "${TASKS[@]}"; do
  gpu=${GPUS[$((i % ${#GPUS[@]}))]}
  short=$(basename "$task" | sed 's/_GR1ArmsAndWaistFourierHands_Env//')
  GPU=$gpu N_EPISODES=$N_EPISODES ENV_NAME=$task OUT=$RUN/$short \
    bash "$REPO/scripts/robolab_eval_one_task.sh" > "$REPO/logs/task-${short}.out" 2>&1 &
  pids+=($!); i=$((i + 1))
  # 같은 GPU 를 다시 쓰게 되면 앞의 것이 끝날 때까지 기다린다
  [ $((i % ${#GPUS[@]})) -eq 0 ] && wait "${pids[@]}" && pids=()
done
wait
echo "== $RUN"
for d in "$RUN"/*/; do echo "$(basename "$d"): $(grep -m1 -oE 'Success rate: [0-9.]+' "$d/sim.log")"; done
