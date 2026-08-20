#!/usr/bin/env bash
#SBATCH --job-name=lda-rc-all
#SBATCH --partition=A100-80GB
#SBATCH --qos=hpgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-23%8
#SBATCH --output=logs/task-%a-%A.out
# LDA-1B x RoboCasa-GR1 관통 테스트.
#   프로세스 2개가 websocket 으로 통신한다:
#     [ttt-world]    정책 서버 (6.8B 모델)
#     [robocasa-gr1] 시뮬레이터 (mujoco/EGL)
#   두 env 는 의존성이 충돌해 절대 합칠 수 없다 (mujoco 3.2.6 vs 3.11 등).
set -uo pipefail

REPO=/home1/khj20343/TTT_world
LDA=$REPO/third_party/LDA-1B
WEIGHTS=/home/khj20343/TTT_world/pretrained
# 저자 머신 경로가 박힌 config 를 패치한 뷰. 서버(가중치)와 시뮬(정규화 통계) 양쪽이 쓴다.
CKPT=$WEIGHTS/ckpt/LDA-robocasa-local/checkpoints/LDA-robocasa.pt

# 배열 인덱스로 태스크를 고른다. 포트도 인덱스별로 분리해 동시 실행 시 충돌을 막는다.
ENV_NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$REPO/scripts/tasks.txt")
N_EPISODES=${N_EPISODES:-50}
N_ENVS=${N_ENVS:-1}
MAX_STEPS=${MAX_STEPS:-720}
N_ACTION_STEPS=${N_ACTION_STEPS:-12}
PORT=$((5678 + SLURM_ARRAY_TASK_ID))

OUT=/home/khj20343/TTT_world/results/rc_eval_${SLURM_ARRAY_JOB_ID}/$(basename "$ENV_NAME")
mkdir -p "$OUT"
echo "출력: $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ---------------------------------------------------------------- 정책 서버
echo "[1] 정책 서버 기동 (ttt-world env)"
cd "$LDA"
PYTHONPATH="$LDA:${PYTHONPATH:-}" \
  /home1/khj20343/anaconda3/envs/ttt-world/bin/python \
  deployment/model_server/server_policy.py \
    --ckpt_path "$CKPT" --port "$PORT" --use_bf16 --idle_timeout -1 \
    > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT INT TERM

# 포트가 열릴 때까지 대기 (모델 로딩에 수십 초)
echo -n "    서버 대기"
for i in $(seq 1 120); do
  if ! kill -0 $SERVER_PID 2>/dev/null; then
    echo " -> 서버가 죽었다"; tail -25 "$OUT/server.log"; exit 1
  fi
  if /home1/khj20343/anaconda3/envs/ttt-world/bin/python -c "
import socket,sys
s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT))==0 else 1)" 2>/dev/null; then
    echo " -> 준비됨 (${i}0초 이내)"; break
  fi
  sleep 10
done

# ---------------------------------------------------------------- 시뮬레이터
echo "[2] 시뮬레이터 실행 (robocasa-gr1 env)"
echo "    env=$ENV_NAME  episodes=$N_EPISODES  max_steps=$MAX_STEPS  n_action_steps=$N_ACTION_STEPS"
T0=$SECONDS
MUJOCO_GL=egl PYTHONPATH="$LDA:${PYTHONPATH:-}" \
  /home1/khj20343/anaconda3/envs/robocasa-gr1/bin/python \
  examples/Robocasa_tabletop/eval_files/simulation_env.py \
    --args.env_name "$ENV_NAME" \
    --args.port "$PORT" \
    --args.n_episodes "$N_EPISODES" \
    --args.n_envs "$N_ENVS" \
    --args.max_episode_steps "$MAX_STEPS" \
    --args.n_action_steps "$N_ACTION_STEPS" \
    --args.video_out_path "$OUT/videos" \
    --args.pretrained_path "$CKPT" \
    2>&1 | tee "$OUT/sim.log" | grep -viE "^\[robosuite (WARNING|INFO)\]|mimicgen|libEGL warning|UserWarning|logger.warn"
ELAPSED=$((SECONDS - T0))

echo "[3] 요약"
echo "    소요 ${ELAPSED}s / ${N_EPISODES} 에피소드 = $((ELAPSED / N_EPISODES))s per episode"
grep -iE "success rate|Results for" "$OUT/sim.log" | tail -5
echo "    로그: $OUT/{server.log,sim.log}"
