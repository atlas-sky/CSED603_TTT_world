#!/usr/bin/env bash
# LDA-1B x RoboCasa-GR1 한 태스크 평가 — robolab 도커 컨테이너용 (eval_one_task.sbatch 의 SLURM 없는 판).
#   [ttt-world]    정책 서버  ←websocket→  [robocasa-gr1] 시뮬레이터 (mujoco/EGL)
#
# 사용 (호스트에서):
#   docker exec -e GPU=3 -e N_EPISODES=5 robolab bash /workspace/robolab/TTT_world/scripts/robolab_eval_one_task.sh
set -uo pipefail

REPO=${REPO:-/workspace/robolab/TTT_world}   # 배포 이미지에서는 /workspace/TTT_world
LDA=$REPO/third_party/LDA-1B
ENVS=$REPO/envs/miniforge/envs
export CUDA_HOME=$ENVS/ttt-world   # deepspeed import 용 nvcc
GPU=${GPU:-0}
ENV_NAME=${ENV_NAME:-gr1_unified/PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env}
N_EPISODES=${N_EPISODES:-10}
MAX_STEPS=${MAX_STEPS:-720}
N_ACTION_STEPS=${N_ACTION_STEPS:-12}
PORT=${PORT:-$((5678 + GPU))}
# 저자 머신 경로가 박힌 config 를 패치한 뷰(4KB). 공유 볼륨(pretrained/)이 아니라 컨테이너 안 /tmp 에 포트별로 만든다 —
# 여러 컨테이너(robolab, ttt-world)나 한 컨테이너의 GPU 별 동시 실행이 서로의 뷰를 덮어쓰지 않도록.
if [ -z "${CKPT:-}" ]; then
  CKPT=$(PYTHONPATH="$REPO" "$ENVS/ttt-world/bin/python" -c "
from ttt.adapters.lda import make_local_checkpoint_view
W='$REPO/pretrained'
print(make_local_checkpoint_view(W+'/ckpt/LDA-robocasa/checkpoints/LDA-robocasa.pt', '/tmp/lda_ckpt_view_$PORT',
      {'framework.qwenvl.base_vlm': W+'/vlm/Qwen3-VL-4B-Instruct', 'framework.action_model.vision_encoder_path': W}))
" | tail -1)
fi
OUT=${OUT:-$REPO/results/rc_eval_$(date +%Y%m%d_%H%M%S)_gpu${GPU}}
mkdir -p "$OUT"
echo "출력: $OUT  (GPU $GPU, port $PORT)"

cd "$LDA"
echo "[1] 정책 서버 기동"
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="$LDA" "$ENVS/ttt-world/bin/python" \
  deployment/model_server/server_policy.py \
    --ckpt_path "$CKPT" --port "$PORT" --use_bf16 --idle_timeout -1 \
    > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT INT TERM

echo -n "    서버 대기"
for i in $(seq 1 120); do
  kill -0 $SERVER_PID 2>/dev/null || { echo " -> 서버가 죽었다"; tail -25 "$OUT/server.log"; exit 1; }
  "$ENVS/ttt-world/bin/python" -c "
import socket,sys
s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT))==0 else 1)" 2>/dev/null && { echo " -> 준비됨"; break; }
  sleep 10
done

echo "[2] 시뮬레이터: $ENV_NAME  episodes=$N_EPISODES"
T0=$SECONDS
CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl PYTHONPATH="$LDA" "$ENVS/robocasa-gr1/bin/python" \
  examples/Robocasa_tabletop/eval_files/simulation_env.py \
    --args.env_name "$ENV_NAME" \
    --args.port "$PORT" \
    --args.n_episodes "$N_EPISODES" \
    --args.n_envs 1 \
    --args.max_episode_steps "$MAX_STEPS" \
    --args.n_action_steps "$N_ACTION_STEPS" \
    --args.video_out_path "$OUT/videos" \
    --args.pretrained_path "$CKPT" \
    2>&1 | tee "$OUT/sim.log" | grep -viE "^\[robosuite (WARNING|INFO)\]|mimicgen|libEGL warning|UserWarning|logger.warn"

echo "[3] 요약: $((SECONDS - T0))s / $N_EPISODES 에피소드"
grep -iE "success rate|Results for" "$OUT/sim.log" | tail -5
