#!/usr/bin/env bash
# frozen LDA rollout 을 수집해 기록한다 (experiments/collect_rollouts.py). 슬롯마다 정책 서버 하나를 띄우고,
# 태스크를 슬롯에 라운드로빈으로 나눠 차례로 돌린다. 이미 저장된 에피소드는 건너뛴다.
#   [ttt-world]    정책 서버 (R1 과 같은 server_policy.py --use_bf16)  ←websocket→  [robocasa-gr1] 수집 클라이언트
#
#   OUT=results/rollouts/r16 EPISODES=0:4 GPUS="0 1 2 3 4 5 6 7" SLOTS_PER_GPU=2 bash scripts/collect_rollouts.sh
#
# closed-loop TTT: SERVER=ttt 이면 experiments/ttt_policy_server.py 를 띄운다 (CONFIG 가 비면 frozen, lda_dit 경로).
#   OUT=results/rollouts/cam_ttt SERVER=ttt CONFIG=id:vit:all:3e-4 SHIFT=camera GPUS="4 5 6 7" SLOTS_PER_GPU=1 \
#     BASE_PORT=5900 bash scripts/collect_rollouts.sh
#
# GR1-Plus 섭동 env: GR1_PLUS=<selector> (camera, noise_L3, clean ...). EPISODES 는 그 selector 의 변형 번호 구간.
#   결과 줄(성공 여부)은 $OUT/episodes/<task>.jsonl 에도 남는다 (eval_gr1_plus 와 같은 형식).
#   OUT=results/gr1p/cam_ttt SERVER=ttt CONFIG=id:vit:all:3e-4 GR1_PLUS=camera EPISODES=0:10 bash scripts/collect_rollouts.sh
set -uo pipefail
REPO=${REPO:-/workspace/robolab/TTT_world}
LDA=$REPO/third_party/LDA-1B
ENVS=$REPO/envs/miniforge/envs
export CUDA_HOME=$ENVS/ttt-world   # deepspeed import 용 nvcc
OUT=$(realpath -m "${OUT:-$REPO/results/rollouts/r16}")
EPISODES=${EPISODES:-0:4}
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
SLOTS_PER_GPU=${SLOTS_PER_GPU:-2}   # 서버 bf16 ~19GB, 48GB 카드에 둘
BASE_PORT=${BASE_PORT:-5800}
SERVER=${SERVER:-lda}   # lda: R1 과 같은 server_policy.py --use_bf16 / ttt: experiments/ttt_policy_server.py
                        # guided: experiments/guided_ttt_policy_server.py (§5.2), 옵션은 GUIDED_ARGS="--select guided ..."
CONFIG=${CONFIG:-}      # SERVER=ttt 일 때 replay_ttt 설정 문자열, 비면 frozen
SHIFT=${SHIFT:-none}    # 정책이 받는 화면에 거는 이동 (ttt.envs.view_shift)
GR1_PLUS=${GR1_PLUS:-}  # GR1-Plus selector. 비면 gr1_unified (섭동 없음)
TAG=$(basename "$OUT")  # 로그 이름. 두 실행을 동시에 돌려도 겹치지 않게
LOGDIR=${LOGDIR:-$REPO/logs}   # 클러스터 잡은 노드 로컬 디스크로 (scripts/search_unit.sbatch)
mkdir -p "$OUT" "$LOGDIR"

mapfile -t TASKS < <(sed -E 's#gr1_unified/##; s#_GR1ArmsAndWaistFourierHands_Env##' "$REPO/scripts/tasks.txt")
if [ -n "${ONLY_TASKS:-}" ]; then TASKS=($ONLY_TASKS); fi   # 예) ONLY_TASKS="PnPCanToDrawerClose"
NSLOT=$(( ${#GPUS[@]} * SLOTS_PER_GPU ))

run_slot() {
  local s=$1 gpu=${GPUS[$(( $1 % ${#GPUS[@]} ))]} port=$((BASE_PORT + $1))
  local log=$LOGDIR/collect_${TAG}_slot$s.log
  local ckpt
  ckpt=$(PYTHONPATH="$REPO" "$ENVS/ttt-world/bin/python" -c "
from ttt.adapters.lda import make_local_checkpoint_view
W='${TTT_PRETRAINED:-$REPO/pretrained}'
print(make_local_checkpoint_view(W+'/ckpt/LDA-robocasa/checkpoints/LDA-robocasa.pt', '/tmp/lda_ckpt_view_$port',
      {'framework.qwenvl.base_vlm': W+'/vlm/Qwen3-VL-4B-Instruct', 'framework.action_model.vision_encoder_path': W}))
" | tail -1)
  # exec: 서브셸이 python 으로 바뀌어야 $! 가 서버 자신이고, 끝에서 kill 이 서버를 죽인다
  if [ "$SERVER" = guided ]; then   # §5.2 instruction-guided layer selection (GUIDED_ARGS 그대로 넘긴다)
    (cd "$REPO" && CUDA_VISIBLE_DEVICES=$gpu exec "$ENVS/ttt-world/bin/python" experiments/guided_ttt_policy_server.py \
      --port "$port" ${GUIDED_ARGS:-} --log "$OUT/server_slot$s.jsonl") \
      > "$LOGDIR/collect_${TAG}_server$s.log" 2>&1 &
  elif [ "$SERVER" = ttt ]; then
    (cd "$REPO" && CUDA_VISIBLE_DEVICES=$gpu exec "$ENVS/ttt-world/bin/python" experiments/ttt_policy_server.py \
      --port "$port" ${CONFIG:+--config "$CONFIG"} --log "$OUT/server_slot$s.jsonl") \
      > "$LOGDIR/collect_${TAG}_server$s.log" 2>&1 &
  else
    (cd "$LDA" && CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$LDA" exec "$ENVS/ttt-world/bin/python" \
      deployment/model_server/server_policy.py --ckpt_path "$ckpt" --port "$port" --use_bf16 --idle_timeout -1) \
      > "$LOGDIR/collect_${TAG}_server$s.log" 2>&1 &
  fi
  local server=$!
  for i in $(seq 1 120); do   # 서버 준비 대기 (최대 20분)
    kill -0 $server 2>/dev/null || { echo "[slot $s] 서버가 죽었다"; return 1; }
    "$ENVS/ttt-world/bin/python" -c "
import socket,sys
s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)" 2>/dev/null && break
    sleep 10
  done
  for ((t = s; t < ${#TASKS[@]}; t += NSLOT)); do
    echo "[slot $s gpu $gpu] $(date +%T) ${TASKS[$t]}"
    mkdir -p "$OUT/episodes"
    (cd "$LDA" && CUDA_VISIBLE_DEVICES=$gpu MUJOCO_GL=egl PYTHONPATH="$LDA:$REPO" \
      GR1_PLUS_EPISODE_LOG="$OUT/episodes/${TASKS[$t]}.jsonl" "$ENVS/robocasa-gr1/bin/python" \
      "$REPO/experiments/collect_rollouts.py" --task "${TASKS[$t]}" --episodes "$EPISODES" --port "$port" \
      --ckpt "$ckpt" --out "$OUT" --shift "$SHIFT" ${GR1_PLUS:+--gr1-plus "$GR1_PLUS"}) 2>&1 \
      | grep --line-buffered -viE "robosuite (WARNING|INFO)|mimicgen|libEGL|UserWarning|logger.warn|passive_env_checker" >> "$log"
  done
  kill $server 2>/dev/null
  echo "[slot $s] $(date +%T) done"
}

echo "== $OUT  (${#TASKS[@]} tasks x $EPISODES, $NSLOT slots, server=$SERVER ${CONFIG:-frozen} ${GUIDED_ARGS:-}, shift=$SHIFT, gr1_plus=${GR1_PLUS:-none})"
for ((s = 0; s < NSLOT; s++)); do
  run_slot $s &
  sleep 30   # 체크포인트(14GB) 로딩이 한꺼번에 몰리지 않게
done
wait
echo "== 완료 $(find "$OUT" -name 'ep*.npz' ! -name '*.tmp.npz' | wc -l) episodes"
