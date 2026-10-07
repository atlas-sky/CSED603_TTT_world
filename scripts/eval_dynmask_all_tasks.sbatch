#!/usr/bin/env bash
#SBATCH --job-name=dynmask-24
#SBATCH --partition=A100-80GB
#SBATCH --qos=hpgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-71%16
#SBATCH --output=logs/dynmask24-%a-%A.out
# 프레임별 static / dynamic 마스킹을 논문 프로토콜(24 tasks x 51 trials)로 평가한다.
#
# 기존 static/dynamic 수치(none 55.6 / static 50.4 / dynamic 6.4)는 1태스크 x 5시드
# x 50에피소드였다. 논문은 "evaluate each task with 51 trials" 이므로 그 수치는
# 다른 마스킹 조건들과 직접 비교할 수 없다. 여기서 같은 기준으로 다시 잰다.
#
# 마스크는 정책 서버에서 적용한다(env 쪽 세그멘테이션 마스킹과는 경로가 다르다).
# 서버는 매 호출마다 [과거, 현재] 프레임 쌍을 받으므로, 그 두 장의 밝기 차로
# 그 시점의 움직임을 재고 유효 픽셀을 순위로 반씩 갈라 static/dynamic 을 만든다.
# 순위 기반이라 두 마스크의 면적은 항상 정확히 같다.
set -uo pipefail

REPO=/home1/khj20343/TTT_world
LDA=$REPO/third_party/LDA-1B
CKPT=/home/khj20343/TTT_world/pretrained/ckpt/LDA-robocasa-local/checkpoints/LDA-robocasa.pt
VAR_MAP=/home/khj20343/TTT_world/results/var_map.npy

# frame:* 는 관측이 올 때마다 마스크를 새로 만든다. 고정 마스크(static/dynamic)는
# 한 태스크의 롤아웃으로 정의한 영역을 전 태스크에 쓰는 셈이라 조건 자체가 오염된다
# (실측: PnPCanToDrawer 에서 static 4% / dynamic 71% 로 결론이 뒤집혔다).
CONDS=(none frame:static frame:dynamic)
N_TASKS=24
COND=${CONDS[$((SLURM_ARRAY_TASK_ID / N_TASKS))]}
TAG=${COND/:/_}                       # 디렉터리 이름에는 콜론을 쓰지 않는다
TASK_IDX=$((SLURM_ARRAY_TASK_ID % N_TASKS))

ENV_NAME=$(sed -n "$((TASK_IDX + 1))p" "$REPO/scripts/tasks.txt")   # gr1_unified/<class>
CLASS=${ENV_NAME#gr1_unified/}

N_EPISODES=${N_EPISODES:-51}          # 논문과 동일
MAX_STEPS=${MAX_STEPS:-720}
N_ACTION_STEPS=${N_ACTION_STEPS:-12}
SEED=${SEED:-7}
MASK_FRAC=${MASK_FRAC:-0.5}
BLUR_SIGMA=${BLUR_SIGMA:-12.0}
# 시드를 병렬로 돌릴 때 같은 노드에서 포트가 겹치지 않게 시드별로 베이스를 띄운다
PORT=$(( ${PORT_BASE:-7500} + SLURM_ARRAY_TASK_ID ))

OUT=${RESULT_ROOT:-/home/khj20343/TTT_world/results/framemask24}/${TAG}/${CLASS}
mkdir -p "$OUT"
echo "조건=$COND  태스크=$CLASS  에피소드=$N_EPISODES  포트=$PORT"
echo "출력: $OUT"

echo "[1] 마스킹 정책 서버"
cd "$LDA"
PYTHONPATH="$REPO:$LDA:${PYTHONPATH:-}" \
  /home1/khj20343/anaconda3/envs/ttt-world/bin/python \
  "$REPO/ttt/serve/masked_policy_server.py" \
    --ckpt_path "$CKPT" --port "$PORT" --use_bf16 --idle_timeout -1 \
    --mask-mode "$COND" --mask-frac "$MASK_FRAC" --blur-sigma "$BLUR_SIGMA" \
    --var-map "$VAR_MAP" > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT INT TERM

echo -n "    서버 대기"
for i in $(seq 1 120); do
  kill -0 $SERVER_PID 2>/dev/null || { echo " -> 죽었다"; tail -25 "$OUT/server.log"; exit 1; }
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
grep -iE "mask .*:|가린 면적" "$OUT/server.log" | head -2
grep -iE "success rate" "$OUT/sim.log" | tail -1
