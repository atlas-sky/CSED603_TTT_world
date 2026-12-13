#!/usr/bin/env bash
# replay_ttt 를 GPU 4장 x 2 슬롯으로. RUN / SRC(rollout 폴더 또는 빈 값=heldout) / EPISODES / CONFIGS
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ENVS=$REPO/envs/miniforge/envs
PY=$ENVS/ttt-world/bin/python
export CUDA_HOME=$ENVS/ttt-world
RUN=${RUN:?}; EPISODES=${EPISODES:-0:3}; EXTRA=${EXTRA:-}
GPUS=(${GPUS:-0 1 2 3}); SLOTS=${SLOTS:-2}
N=$(( ${#GPUS[@]} * SLOTS ))
mkdir -p $REPO/logs
for ((s = 0; s < N; s++)); do
  gpu=${GPUS[$(( s % ${#GPUS[@]} ))]}
  CUDA_VISIBLE_DEVICES=$gpu $PY $REPO/experiments/replay_ttt.py --run $RUN --episodes $EPISODES \
    --shard $s --num-shards $N $EXTRA --configs $CONFIGS > $REPO/logs/replay_${RUN}_shard$s.log 2>&1 &
  sleep 10
done
wait
echo "== done $RUN"
