#!/usr/bin/env bash
#SBATCH --job-name=lda-mask
#SBATCH --partition=A100-80GB
#SBATCH --qos=hpgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%j.out
# 관측 마스킹이 성공률에 미치는 영향.
#   가설: WAM 은 움직임에서 액션을 뽑으므로 정적 영역을 가려도 성능이 유지된다.
#   정책 서버만 ttt/serve/masked_policy_server.py 로 바꾸고 시뮬 쪽은 그대로 쓴다.
set -uo pipefail

REPO=/home1/khj20343/TTT_world
LDA=$REPO/third_party/LDA-1B
CKPT=/home/khj20343/TTT_world/pretrained/ckpt/LDA-robocasa-local/checkpoints/LDA-robocasa.pt

ENV_NAME=${ENV_NAME:-gr1_unified/PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env}
N_EPISODES=${N_EPISODES:-50}
MAX_STEPS=${MAX_STEPS:-720}
N_ACTION_STEPS=${N_ACTION_STEPS:-12}
PORT=${PORT:-5900}
MASK_MODE=${MASK_MODE:-none}
MASK_FRAC=${MASK_FRAC:-0.5}
BLUR_SIGMA=${BLUR_SIGMA:-12.0}
VAR_MAP=${VAR_MAP:-}
RECORD_DIR=${RECORD_DIR:-}
SEED=${SEED:-7}
TAG=${TAG:-$(echo "$MASK_MODE" | tr ':' '_')}

OUT=${OUT_ROOT:-/home/khj20343/TTT_world/results}/${TAG}_seed${SEED}
mkdir -p "$OUT"
echo "출력: $OUT"
echo "조건: mask=$MASK_MODE seed=$SEED frac=$MASK_FRAC sigma=$BLUR_SIGMA episodes=$N_EPISODES"
nvidia-smi --query-gpu=name --format=csv,noheader

EXTRA=()
[ -n "$VAR_MAP" ]    && EXTRA+=(--var-map "$VAR_MAP")
[ -n "$RECORD_DIR" ] && EXTRA+=(--record-dir "$RECORD_DIR")

echo "[1] 마스킹 정책 서버 기동"
cd "$LDA"
PYTHONPATH="$REPO:$LDA:${PYTHONPATH:-}" \
  /home1/khj20343/anaconda3/envs/ttt-world/bin/python \
  "$REPO/ttt/serve/masked_policy_server.py" \
    --ckpt_path "$CKPT" --port "$PORT" --use_bf16 --idle_timeout -1 \
    --mask-mode "$MASK_MODE" --mask-frac "$MASK_FRAC" --blur-sigma "$BLUR_SIGMA" \
    "${EXTRA[@]}" > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT INT TERM

echo -n "    서버 대기"
for i in $(seq 1 120); do
  kill -0 $SERVER_PID 2>/dev/null || { echo " -> 서버가 죽었다"; tail -25 "$OUT/server.log"; exit 1; }
  if /home1/khj20343/anaconda3/envs/ttt-world/bin/python -c "
import socket,sys; s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT))==0 else 1)" 2>/dev/null; then
    echo " -> 준비됨"; break
  fi
  sleep 10
done

echo "[2] 시뮬레이터"
T0=$SECONDS
# $REPO 를 넣어야 시뮬 쪽에서 ttt.envs.masked_gr1 을 import 할 수 있다
# (env 이름을 "ttt.envs.masked_gr1:gr1_masked/..." 로 주면 gymnasium 이 먼저 import 한다)
MUJOCO_GL=egl PYTHONPATH="$REPO:$LDA:${PYTHONPATH:-}" \
  /home1/khj20343/anaconda3/envs/robocasa-gr1/bin/python \
  examples/Robocasa_tabletop/eval_files/simulation_env.py \
    --args.env_name "$ENV_NAME" --args.port "$PORT" \
    --args.n_episodes "$N_EPISODES" --args.n_envs 1 \
    --args.max_episode_steps "$MAX_STEPS" --args.n_action_steps "$N_ACTION_STEPS" \
    --args.seed "$SEED" \
    --args.video_out_path "$OUT/videos" --args.pretrained_path "$CKPT" \
    2>&1 | tee "$OUT/sim.log" | grep -viE "^\[robosuite (WARNING|INFO)\]|mimicgen|libEGL warning|UserWarning|logger.warn"

echo "[3] 결과"
echo "    mask=$MASK_MODE seed=$SEED  소요 $((SECONDS-T0))s"
grep -iE "가린 면적|mask .*:" "$OUT/server.log" | head -2
grep -iE "success rate" "$OUT/sim.log" | tail -1
