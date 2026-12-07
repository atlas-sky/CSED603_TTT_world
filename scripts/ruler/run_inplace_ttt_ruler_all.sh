#!/usr/bin/env bash
# In-Place TTT RULER 평가 묶음: Qwen3-4B(파이프라인 검증) + zhongweixie 32k/64k baseline·TTT 4개.
# 모델 다운로드(scripts/hf_wget_download.sh)가 끝나는 대로(파일 크기를 HF API 와 대조) 각 평가를 시작한다.
#
#   nohup bash scripts/ruler/run_inplace_ttt_ruler_all.sh > logs/ruler_inplace_ttt_all.log 2>&1 &
set -uo pipefail
REPO=${REPO:-/workspace/robolab/TTT_world}
L=$REPO/pretrained/llm
PY=$REPO/envs/miniforge/bin/python
export WORK=${WORK:-$REPO/results/ruler_inplace_ttt}

wait_download() {   # <repo_id> <local_dir>
  until "$PY" - "$1" "$2" <<'PY'
import json, os, sys, urllib.request, ssl
repo, d = sys.argv[1:]
ctx = ssl._create_unverified_context()
info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true", context=ctx))
bad = [s["rfilename"] for s in info["siblings"]
       if not os.path.exists(os.path.join(d, s["rfilename"])) or os.path.getsize(os.path.join(d, s["rfilename"])) != s.get("size")]
sys.exit(1 if bad else 0)
PY
  do sleep 60; done
  echo "[$(date +%T)] 다운로드 완료: $1"
}

run() {   # <gpu> <repo_id> <name> <lens> [yarn]
  local gpu=$1 repo=$2 name=$3 lens=$4 yarn=${5:-}
  wait_download "$repo" "$L/$name"
  GPU=$gpu LENS="$lens" bash "$REPO/scripts/ruler/run_ruler.sh" "$name" "$L/$name" $yarn
}

( run 4 Qwen/Qwen3-4B Qwen3-4B "4k 8k 16k 32k"
  GPU=4 LENS=64k bash "$REPO/scripts/ruler/run_ruler.sh" Qwen3-4B-yarn4 "$L/Qwen3-4B" 4 ) &
run 5 zhongweixie/inplace-ttt-qwen3-4b-32k-baseline inplace-ttt-qwen3-4b-32k-baseline "4k 8k 16k 32k" &
run 5 zhongweixie/inplace-ttt-qwen3-4b-32k-ttt      inplace-ttt-qwen3-4b-32k-ttt      "4k 8k 16k 32k" &
run 6 zhongweixie/inplace-ttt-qwen3-4b-64k-baseline inplace-ttt-qwen3-4b-64k-baseline "4k 8k 16k 32k 64k" &
run 7 zhongweixie/inplace-ttt-qwen3-4b-64k-ttt      inplace-ttt-qwen3-4b-64k-ttt      "4k 8k 16k 32k 64k" &
wait
echo "[$(date +%T)] 전부 완료"
bash "$REPO/scripts/ruler/summarize_ruler.sh" "$WORK"
