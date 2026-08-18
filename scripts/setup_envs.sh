#!/usr/bin/env bash
# env A (starVLA + LDA + ttt 본체) 셋업. cosmos-policy 는 자체 SETUP.md 를 따른다.
set -euo pipefail
ENV_NAME="${1:-ttt-world}"

conda create -y -n "$ENV_NAME" python=3.10
eval "$(conda shell.bash hook)" && conda activate "$ENV_NAME"

pip install -r third_party/starVLA/requirements.txt
pip install -e .

echo "완료. cosmos-policy 는 third_party/cosmos-policy/SETUP.md 참고 (별도 env 필수)."
