#!/usr/bin/env bash
# TTT-World 이미지로 컨테이너를 띄운다. 가중치/데이터셋/결과는 호스트 디렉터리를 볼륨으로 붙인다.
#
#   PRETRAINED=/data/ttt/pretrained DATASETS=/data/ttt/datasets RESULTS=/data/ttt/results \
#     bash scripts/run_docker.sh [이름] [이미지]
#
# 컨테이너 안에서:
#   bash scripts/robolab_smoke_lda.sh                      # GPU=<n>
#   GPUS="0 1 2 3" N_TASKS=4 bash scripts/robolab_eval_tasks.sh
#
# DEV=1 이면 코드 디렉터리(ttt, experiments, scripts, docs, tests, third_party, logs)를 이 레포에서 마운트한다.
# 호스트에서 고친 코드가 컨테이너에서 바로 돌고, 컨테이너 안에서 고친 것도 레포에 남는다.
# envs/ 와 benchmarks/ 는 이미지 것을 그대로 쓴다 (레포 전체를 마운트하면 이미지의 conda env 가 가려진다).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${1:-ttt-world}"
IMAGE="${2:-ttt-world:latest}"
PRETRAINED="${PRETRAINED:-$REPO_ROOT/pretrained}"
DATASETS="${DATASETS:-$REPO_ROOT/datasets}"
RESULTS="${RESULTS:-$REPO_ROOT/results}"
mkdir -p "$PRETRAINED" "$DATASETS" "$RESULTS"
CODE_MOUNTS=()
if [ "${DEV:-0}" = 1 ]; then
  mkdir -p "$REPO_ROOT/logs"
  for d in ttt experiments scripts docs tests third_party logs; do
    CODE_MOUNTS+=(-v "$REPO_ROOT/$d":/workspace/TTT_world/$d)
  done
fi

docker run -d --name "$NAME" --gpus all --ipc=host --network=host \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -v "$(realpath "$PRETRAINED")":/workspace/TTT_world/pretrained \
  -v "$(realpath "$DATASETS")":/workspace/TTT_world/datasets \
  -v "$(realpath "$RESULTS")":/workspace/TTT_world/results \
  "${CODE_MOUNTS[@]}" \
  "$IMAGE" sleep infinity
echo "실행: docker exec -it $NAME bash"
