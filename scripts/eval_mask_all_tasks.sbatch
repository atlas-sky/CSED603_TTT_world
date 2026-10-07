#!/usr/bin/env bash
#SBATCH --job-name=mask-24
#SBATCH --partition=A100-80GB
#SBATCH --qos=hpgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-215%12
#SBATCH --output=logs/mask24-%a-%A.out
# 마스킹 조건별 24태스크 평가 — 논문 프로토콜(24 tasks x 51 trials)에 맞춘다.
#
#   논문: "Following the GR00T evaluation protocol, we finetune all models using
#          1,000 trajectories per task and evaluate each task with 51 trials."
#
# 1태스크 x 여러 시드로는 (a) 표본이 부족하고 (b) 논문 수치와 직접 비교가 안 된다.
# 조건당 24 x 51 = 1224 에피소드 -> 표준오차 약 1.4%p 로, 5%p 수준 효과도 구분된다.
#
# 배열 인덱스 -> (조건, 태스크). 조건은 중요한 것부터 배치해 먼저 끝나게 한다.
set -uo pipefail

REPO=/home1/khj20343/TTT_world
LDA=$REPO/third_party/LDA-1B
CKPT=/home/khj20343/TTT_world/pretrained/ckpt/LDA-robocasa-local/checkpoints/LDA-robocasa.pt

CONDS=(none robot robot_shuffled object object_shuffled hand hand_shuffled arm distractor)
N_TASKS=24
COND_IDX=$((SLURM_ARRAY_TASK_ID / N_TASKS))
TASK_IDX=$((SLURM_ARRAY_TASK_ID % N_TASKS))
COND=${CONDS[$COND_IDX]}

BASE_TASK=$(sed -n "$((TASK_IDX + 1))p" "$REPO/scripts/tasks.txt")   # gr1_unified/<class>
CLASS=${BASE_TASK#gr1_unified/}
ENV_NAME="ttt.envs.masked_gr1:gr1_masked/${CLASS}__${COND}"

N_EPISODES=${N_EPISODES:-51}          # 논문과 동일
MAX_STEPS=${MAX_STEPS:-720}
N_ACTION_STEPS=${N_ACTION_STEPS:-12}
SEED=${SEED:-7}
PORT=$((7000 + SLURM_ARRAY_TASK_ID))

OUT=${RESULT_ROOT:-/home/khj20343/TTT_world/results/mask24}/${COND}/${CLASS}
mkdir -p "$OUT"
echo "조건=$COND  태스크=$CLASS  에피소드=$N_EPISODES  포트=$PORT"
echo "출력: $OUT"

# 차폐 방식: 기본 완전 차폐(black). 블러는 저주파가 남아 정보가 새므로 쓰지 않는다.
export TTT_MASK_FILL=${TTT_MASK_FILL:-black}
echo "차폐: $TTT_MASK_FILL"

echo "[1] 정책 서버 (마스킹은 env 쪽에서 한다)"
cd "$LDA"
PYTHONPATH="$REPO:$LDA:${PYTHONPATH:-}" \
  /home1/khj20343/anaconda3/envs/ttt-world/bin/python \
  deployment/model_server/server_policy.py \
    --ckpt_path "$CKPT" --port "$PORT" --use_bf16 --idle_timeout -1 \
    > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT INT TERM

echo -n "    서버 대기"
for i in $(seq 1 120); do
  kill -0 $SERVER_PID 2>/dev/null || { echo " -> 죽었다"; tail -20 "$OUT/server.log"; exit 1; }
  if /home1/khj20343/anaconda3/envs/ttt-world/bin/python -c "
import socket,sys; s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT))==0 else 1)" 2>/dev/null; then
    echo " -> 준비됨"; break
  fi
  sleep 10
done

echo "[2] 시뮬레이터"
MUJOCO_GL=egl PYTHONPATH="$REPO:$LDA:${PYTHONPATH:-}" \
  /home1/khj20343/anaconda3/envs/robocasa-gr1/bin/python \
  examples/Robocasa_tabletop/eval_files/simulation_env.py \
    --args.env_name "$ENV_NAME" --args.port "$PORT" \
    --args.n_episodes "$N_EPISODES" --args.n_envs 1 \
    --args.max_episode_steps "$MAX_STEPS" --args.n_action_steps "$N_ACTION_STEPS" \
    --args.seed "$SEED" \
    --args.video_out_path "$OUT/videos" --args.pretrained_path "$CKPT" \
    2>&1 | tee "$OUT/sim.log" \
    | grep -viE "^\[robosuite (WARNING|INFO)\]|mimicgen|libEGL warning|UserWarning|logger.warn"

echo "[3] 결과"
grep -iE "가린 면적 평균" "$OUT/sim.log" | tail -1
grep -iE "success rate" "$OUT/sim.log" | tail -1
