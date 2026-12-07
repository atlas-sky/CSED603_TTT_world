#!/usr/bin/env bash
# experiments/replay_ttt.py 를 GPU 여러 장에 샤드로 나눠 돌린다. 에피소드 단위로 나뉘고, 각 샤드는
# 맡은 에피소드마다 frozen + 모든 설정을 돈다. 중단 후 같은 명령으로 다시 돌리면 끝난 것은 건너뛴다.
#
#   RUN=dev GPUS="0 1 2 3 4 5 6 7" EPISODES=0:1 \
#     bash scripts/replay_ttt.sh fd:both:all:1e-4 recon:both:all:1e-4 ...
#   추가 인자(EXTRA)는 그대로 넘어간다: EXTRA="--shift light"
set -uo pipefail
REPO=${REPO:-/workspace/robolab/TTT_world}
RUN=${RUN:?RUN 이름이 필요하다}
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
# 프로세스당 가중치 ~19GB + 갱신 backward 때 최대 ~29GB. 48GB 카드에 둘을 올리면 OOM 이 난다.
SLOTS_PER_GPU=${SLOTS_PER_GPU:-1}
EPISODES=${EPISODES:-0:1}
EXTRA=${EXTRA:-}
PY=$REPO/envs/miniforge/envs/ttt-world/bin/python
export CUDA_HOME=$REPO/envs/miniforge/envs/ttt-world   # deepspeed import 용 nvcc
mkdir -p "$REPO/logs"

N=$(( ${#GPUS[@]} * SLOTS_PER_GPU ))
echo "== $RUN: $N shards, episodes $EPISODES, $# configs"
for ((s = 0; s < N; s++)); do
  gpu=${GPUS[$(( s % ${#GPUS[@]} ))]}
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$REPO/experiments/replay_ttt.py" --run "$RUN" --episodes "$EPISODES" \
    --shard $s --num-shards $N $EXTRA --configs "$@" > "$REPO/logs/replay_ttt_${RUN}_shard${s}.log" 2>&1 &
  sleep 20   # 체크포인트(14GB) 로딩이 한꺼번에 몰리지 않게
done
wait
echo "== 완료 $RUN"
"$PY" "$REPO/scripts/summarize_replay_ttt.py" "$REPO/results/replay_ttt/$RUN"
