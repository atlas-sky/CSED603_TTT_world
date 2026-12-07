#!/usr/bin/env bash
# 한 모델을 여러 RULER 길이로 GPU 하나에서 순차 평가한다 (In-Place TTT 공식 eval.sh 와 같은 진입: import inference_model 후 opencompass).
#
#   GPU=4 LENS="4k 8k 16k 32k" bash scripts/ruler/run_ruler.sh <이름> <HF 경로> [yarn factor]
set -uo pipefail
REPO=${REPO:-/workspace/robolab/TTT_world}
NAME=$1 MPATH=$2 YARN=${3:-}
GPU=${GPU:-4}
LENS=${LENS:-4k 8k 16k 32k}
WORK=${WORK:-$REPO/results/ruler_inplace_ttt}
PY=$REPO/envs/miniforge/envs/inplace-ttt-eval/bin/python
IPT=$REPO/benchmarks/In-Place-TTT
mkdir -p "$WORK" "$REPO/logs"

export COMPASS_DATA_CACHE=$REPO/datasets/opencompass   # ./data/ruler/* 를 여기서 찾는다
export PYTHONPATH=$IPT:$REPO/scripts/ruler:${PYTHONPATH:-}
export RULER_MODEL_NAME=$NAME RULER_MODEL_PATH=$MPATH RULER_WORK_DIR=$WORK
[ -n "$YARN" ] && export RULER_YARN=$YARN
[ -n "${CHAT:-}" ] && export RULER_CHAT=1
[ -n "${MAX_OUT:-}" ] && export RULER_MAX_OUT=$MAX_OUT

cd "$IPT"   # inference_model 패키지 위치
for len in $LENS; do
  echo "[$(date +%T)] $NAME ruler_$len (GPU $GPU${YARN:+, yarn $YARN})"
  RULER_LEN=$len CUDA_VISIBLE_DEVICES=$GPU "$PY" -c "
import inference_model  # TTT 지원 Qwen3/LLaMA 를 transformers Auto* 에 등록 (ttt_mode=False 면 표준 Qwen3 와 같다)
from opencompass.cli.main import main
import sys
sys.argv = ['opencompass', '$REPO/scripts/ruler/ruler_eval.py', '--debug']
main()
" > "$REPO/logs/ruler_${NAME}_${len}${RULER_TASKS:+_${RULER_TASKS//,/+}}.log" 2>&1
  echo "[$(date +%T)] $NAME ruler_$len exit=$? : $(tail -n 3 $(ls -t "$WORK/$NAME/$len"/*/summary/*.csv 2>/dev/null | head -1) 2>/dev/null | tail -1)"
done
