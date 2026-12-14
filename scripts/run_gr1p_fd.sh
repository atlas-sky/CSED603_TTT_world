#!/usr/bin/env bash
# final 5.1: PDF Eq. 2 (L_world) 로 closed-loop TTT. 정답 = 청크 뒤 화면의 DINOv3 feature (forward dynamics,
# 실행한 행동 조건). frozen 짝은 이미 있는 results/gr1p_cl/<범주>_frozen 을 그대로 쓴다
# (같은 서버 · 같은 변형 · 같은 장면 seed · 같은 샘플링 seed, docs/gr1p_closed_loop_results.md §1.4).
#
# η = 3e-4 nsgd 는 id 실행과 한 스텝 크기(‖W‖ 의 0.03%)가 같다. 갱신 방향(loss)만 다르다.
# 두 범주를 GPU 4 장씩 동시에 돌린다. 이미 저장된 에피소드는 건너뛰므로 같은 명령으로 이어 돌린다.
#
#   bash scripts/run_gr1p_fd.sh
#   CONFIG=fd:vit:all:1e-3 TAG=fd_lr1e-3 bash scripts/run_gr1p_fd.sh
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
CONFIG=${CONFIG:-fd:vit:all:3e-4}
TAG=${TAG:-fd}
OUT=$REPO/results/gr1p_cl
PY=$REPO/envs/miniforge/envs/ttt-world/bin/python

run() {   # run <범주> <GPU 목록> <포트>
  local sel=$1 gpus=$2 port=$3
  echo "######## $(date '+%F %T') $sel ($CONFIG, GPU $gpus)"
  REPO=$REPO OUT=$OUT/${sel}_ttt_$TAG SERVER=ttt CONFIG=$CONFIG GR1_PLUS=$sel GPUS="$gpus" SLOTS_PER_GPU=1 \
    BASE_PORT=$port EPISODES=0:10 bash "$REPO/scripts/collect_rollouts.sh"
  "$PY" "$REPO/scripts/summarize_closed_loop.py" "$OUT/${sel}_frozen" "$OUT/${sel}_ttt_$TAG" \
    > "$OUT/${sel}_${TAG}_summary.md" 2>&1
  echo "######## $(date '+%F %T') $sel 끝"; head -12 "$OUT/${sel}_${TAG}_summary.md"
}

# PDF 5.1 의 세 조건: camera · noise (성능이 실제로 떨어지는 두 축) 와 clean (해가 없는지)
( run camera "0 1 2 3" 6000; run clean "0 1 2 3" 6000 ) &
( run noise "4 5 6 7" 6100 ) &
wait
echo "######## $(date '+%F %T') 전부 끝"
