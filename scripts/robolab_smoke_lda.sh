#!/usr/bin/env bash
# LDA-1B 스모크 테스트 — robolab 도커 컨테이너용 (smoke_lda.sbatch 의 SLURM 없는 판).
# DINOv3 스텁(gated 우회)과 경로 패치 뷰(/tmp, 공유 볼륨 밖)를 만들고 experiments/lda_smoke_test.py 를 돌린다.
#
# 사용 (호스트에서):
#   docker exec -e GPU=3 robolab bash /workspace/robolab/TTT_world/scripts/robolab_smoke_lda.sh
set -euo pipefail

REPO=${REPO:-/workspace/robolab/TTT_world}   # 배포 이미지에서는 /workspace/TTT_world
WEIGHTS=$REPO/pretrained
PY=$REPO/envs/miniforge/envs/ttt-world/bin/python
CKPT=$WEIGHTS/ckpt/LDA-robocasa/checkpoints/LDA-robocasa.pt
DINO=$WEIGHTS/dinov3-vits16-pretrain-lvd1689m
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTHONPATH="$REPO/third_party/LDA-1B:$REPO"
export CUDA_HOME=$REPO/envs/miniforge/envs/ttt-world   # deepspeed import 용 nvcc
cd "$REPO"

nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"

# docs/lda_smoke_results.md §7: 원본 DINOv3 는 gated. 정식 접근 권한을 받으면 이 디렉터리를 원본으로 교체한다.
[ -f "$DINO/config.json" ] || "$PY" scripts/build_dinov3_stub.py --checkpoint "$CKPT" --out "$DINO"

"$PY" experiments/lda_smoke_test.py \
  --checkpoint          "$CKPT" \
  --base-vlm            "$WEIGHTS/vlm/Qwen3-VL-4B-Instruct" \
  --vision-encoder-path "$WEIGHTS" \
  --view-dir            "/tmp/lda_ckpt_view_smoke_$$" "$@"
