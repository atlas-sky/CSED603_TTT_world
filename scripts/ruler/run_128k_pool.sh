#!/usr/bin/env bash
# RULER 128k: (모델 × 태스크) 39 개 작업을 GPU 작업자들이 큐에서 하나씩 꺼내 돌린다.
# 128k 는 샘플당 ~47s (모델당 GPU 1장으로 ~17h) 라 태스크 단위로 나눈다. 작업마다 --debug 단일 프로세스로 돌리므로
# import inference_model(TTT 모델 등록)이 유지된다 — OpenCompass 의 비-debug 서브프로세스는 이 등록을 잃는다.
#
#   GPUS="0 1 2 3 4 5 6 7" nohup bash scripts/ruler/run_128k_pool.sh > logs/ruler_128k_pool.log 2>&1 &
set -uo pipefail
REPO=${REPO:-/workspace/robolab/TTT_world}
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
L=$REPO/pretrained/llm
Q=$REPO/logs/ruler_128k_queue.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 128k 피크 ~35.5GiB / 48GB

TASKS="niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3
       niah_multiquery niah_multivalue vt cwe fwe qa_squad qa_hotpotqa"
# 이름|경로|yarn|chat|max_out — 64k 학습 모델은 RoPE 스케일링 없이(외삽), Qwen3-4B 는 검증 설정 그대로(YaRN 4, 채팅, 256)
MODELS=(
  "inplace-ttt-qwen3-4b-64k-ttt|$L/inplace-ttt-qwen3-4b-64k-ttt|||"
  "inplace-ttt-qwen3-4b-64k-baseline|$L/inplace-ttt-qwen3-4b-64k-baseline|||"
  "Qwen3-4B-chat-yarn4|$L/Qwen3-4B-nothink|4|1|256"
)
: > "$Q"
for t in $TASKS; do for m in "${MODELS[@]}"; do echo "$m|$t" >> "$Q"; done; done
echo "[$(date +%T)] 작업 $(wc -l < "$Q")개, GPU ${GPUS[*]}"

pop() { flock "$Q.lock" bash -c 'l=$(head -n1 "$0"); [ -n "$l" ] && sed -i 1d "$0"; printf "%s" "$l"' "$Q"; }

worker() {
  local gpu=$1 job name path yarn chat maxout task
  while job=$(pop) && [ -n "$job" ]; do
    IFS='|' read -r name path yarn chat maxout task <<< "$job"
    GPU=$gpu LENS=128k CHAT=$chat MAX_OUT=$maxout RULER_TASKS=$task \
      bash "$REPO/scripts/ruler/run_ruler.sh" "$name" "$path" $yarn | sed "s/^/[gpu $gpu · $task] /"
  done
}

for g in "${GPUS[@]}"; do worker "$g" & sleep 3; done   # OpenCompass 작업 디렉터리 타임스탬프(초 단위)가 겹치지 않게
wait
echo "[$(date +%T)] 128k 전부 완료"
bash "$REPO/scripts/ruler/summarize_ruler.sh"
