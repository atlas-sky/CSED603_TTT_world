#!/usr/bin/env bash
# HF 모델 저장소를 파일 단위 wget 으로 받는다 (huggingface_hub/xet 다운로드가 이 노드에서 멈추는 경우용). 이어받기 지원.
#   bash scripts/hf_wget_download.sh <repo_id> <out_dir>
set -euo pipefail
REPO=$1 OUT=$2
PY=${PY:-/workspace/robolab/TTT_world/envs/miniforge/bin/python}
mkdir -p "$OUT"
wget -q -O - "https://huggingface.co/api/models/$REPO" \
  | "$PY" -c "import json,sys; print('\n'.join(s['rfilename'] for s in json.load(sys.stdin)['siblings']))" \
  | while read -r f; do
      mkdir -p "$OUT/$(dirname "$f")"
      wget -q -c -O "$OUT/$f" "https://huggingface.co/$REPO/resolve/main/$f"
    done
echo "done $REPO -> $OUT"
