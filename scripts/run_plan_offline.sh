#!/usr/bin/env bash
# 서버 7: plan_offline.py 를 GPU 4장 x SLOTS 로. RUN / SHIFT / EPISODES
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; PY=$REPO/envs/miniforge/envs/ttt-world/bin/python
export CUDA_HOME=$REPO/envs/miniforge/envs/ttt-world
GPUS=(${GPUS:-0 1 2 3}); SLOTS=${SLOTS:-1}; N=$(( ${#GPUS[@]} * SLOTS ))
for ((s = 0; s < N; s++)); do
  CUDA_VISIBLE_DEVICES=${GPUS[$(( s % ${#GPUS[@]} ))]} $PY $REPO/experiments/plan_offline.py --run $RUN --heldout \
    --shift $SHIFT --episodes ${EPISODES:-1:4} --shard $s --num-shards $N > $REPO/logs/plan_${RUN}_shard$s.log 2>&1 &
  sleep 5
done
wait; echo "== done $RUN"
