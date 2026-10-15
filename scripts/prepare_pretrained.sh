#!/usr/bin/env bash
# pretrained/ 를 처음부터 채운다 (컨테이너 안에서 실행). 이미 받은 파일은 크기 검증 후 건너뛴다.
#   LDA-robocasa 14.4GB, Qwen3-VL-4B 8.9GB, Qwen3-0.6B 1.5GB + DINOv3 스텁
set -euo pipefail
REPO=${REPO:-/workspace/TTT_world}
W=$REPO/pretrained
PY=$REPO/envs/miniforge/envs/ttt-world/bin/python
RUN_DIR=$W/ckpt/LDA-robocasa

DEST=$W bash "$REPO/scripts/download_lda_weights.sh" \
  Wayer2/LDA-robocasa:ckpt/LDA-robocasa/checkpoints \
  Qwen/Qwen3-VL-4B-Instruct:vlm/Qwen3-VL-4B-Instruct \
  Qwen/Qwen3-0.6B:llm/Qwen3-0.6B

# read_mode_config 는 <run_dir>/config.yaml + <run_dir>/checkpoints/<name>.pt 레이아웃을 요구한다
for f in config.yaml dataset_statistics.json README.md; do
  [ -f "$RUN_DIR/checkpoints/$f" ] && mv -f "$RUN_DIR/checkpoints/$f" "$RUN_DIR/$f"
done

# docs/lda_smoke_results.md §7: DINOv3 원본은 gated. 체크포인트에서 아키텍처를 역산한 스텁.
[ -f "$W/dinov3-vits16-pretrain-lvd1689m/config.json" ] || \
  PYTHONPATH="$REPO/third_party/LDA-1B:$REPO" "$PY" "$REPO/scripts/build_dinov3_stub.py" \
    --checkpoint "$RUN_DIR/checkpoints/LDA-robocasa.pt" --out "$W/dinov3-vits16-pretrain-lvd1689m"
echo "pretrained 준비 완료: $W"
