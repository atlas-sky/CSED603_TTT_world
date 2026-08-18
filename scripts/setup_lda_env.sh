#!/usr/bin/env bash
# LDA-1B 실행용 env. starVLA 와 핀이 같으므로 두 레포가 이 env 를 공유한다.
# cosmos-policy 는 절대 여기 넣지 않는다 (torch/numpy 충돌).
set -euo pipefail
ENV_NAME="${1:-ttt-world}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

source /home1/khj20343/anaconda3/etc/profile.d/conda.sh
conda create -y -n "$ENV_NAME" python=3.10
conda activate "$ENV_NAME"

pip install --no-cache-dir -r "$REPO_ROOT/third_party/LDA-1B/requirements.txt"

# QWen3.py:59 가 attn_implementation="flash_attention_2" 를 하드코딩해서 필수다.
# 소스 빌드는 매우 느리므로 torch 2.6 / cu12 / py310 / cxx11abiFALSE 프리빌트 휠을 쓴다.
FA_WHL="flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
pip install --no-cache-dir \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/${FA_WHL}"

pip install --no-cache-dir -e "$REPO_ROOT"
echo "완료: conda activate $ENV_NAME"
