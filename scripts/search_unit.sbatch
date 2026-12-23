#!/usr/bin/env bash
#SBATCH --job-name=search
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=6:00:00
#SBATCH --output=/local-data/user-data/%u/job_%j/slurm/task-%a-%A.out
# 탐색 작업 단위 1 개 (조건 1 x 교란 칸 1 x 태스크 묶음, GPU 1 장). 단위 목록은 scripts/make_search_units.py.
#   UNITS=results/search/units/s1_r1.txt sbatch -A gsai-account -p RTX6000ADA,L40S,RTXA6000 --qos=normal \
#     --array=0-223%32 scripts/search_unit.sbatch
# 배열 번호 k = 목록의 k+1 번째 줄. 이미 저장된 에피소드는 건너뛰므로 실패한 단위는 같은 번호로 다시 낸다.
# 파일 수 · 용량 쿼터 때문에 (1) npz 에 정책 화면을 4 쿼리(3.2 초)마다 하나 + 마지막 화면만 넣고 (ROLLOUT_SAVE_FRAMES=4)
#   (2) 단위가 끝나면 npz 를 npz.tar 하나로 묶는다.
# 클러스터 관리자 요청 (2026-12-15): 잡은 /loginN-data 에 직접 쓰지 않는다. 결과 · 로그는 노드 로컬 디스크
#   ($LOCAL_JOB_BASE) 에 쓰고, 끝날 때(실패해도) 결과는 results/search/... 로, 로그는 logs/ 로 한 번에 복사한다.
set -uo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"
ENV_FILE="/run/slurm/job_env_${SLURM_JOB_ID}"   # Prolog 가 만든 로컬 SSD 경로 (TMPDIR, HF_HOME ...)
if [ -f "$ENV_FILE" ]; then set +u; source "$ENV_FILE"; set -u; fi
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 ROLLOUT_SAVE_FRAMES=4

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${UNITS:?UNITS=단위 목록}")
[ -n "$LINE" ] || { echo "단위 목록에 $SLURM_ARRAY_TASK_ID 번이 없다"; exit 1; }
IFS=$'\t' read -r STAGE CELL COND SELECTOR ROOT EPS BUNDLE NBUNDLE ARGS <<< "$LINE"
export GR1_PLUS_ROOT=$ROOT
mapfile -t ALL < <(sed -E 's#gr1_unified/##; s#_GR1ArmsAndWaistFourierHands_Env##' scripts/tasks.txt)
TASKS=()
for ((i = BUNDLE; i < ${#ALL[@]}; i += NBUNDLE)); do TASKS+=("${ALL[$i]}"); done
A=${EPS%%:*}; B=${EPS##*:}; WANT=$(( ${#TASKS[@]} * (B - A) ))
FINAL=$REPO/results/search/$STAGE/$CELL/$COND/${CELL}__${COND}__t$BUNDLE
if [ -f "$FINAL/DONE" ]; then echo "이미 끝난 단위: $FINAL"; exit 0; fi
: "${LOCAL_JOB_BASE:?LOCAL_JOB_BASE 없음 (/run/slurm/job_env)}"
OUT=$LOCAL_JOB_BASE/out; LOGDIR=$LOCAL_JOB_BASE/logs
mkdir -p "$OUT" "$LOGDIR"
[ -d "$FINAL" ] && cp -a "$FINAL/." "$OUT/"   # 앞선 시도가 남긴 에피소드는 이어서 쓴다
copy_back () {   # 끝날 때 한 번만 공유 디스크로
  local L=$REPO/logs/search/$(basename "$FINAL")__$SLURM_JOB_ID ok=0 try
  # 공유 디스크가 잠깐 막힐 때가 있다 (2026-12-16 17:54 Permission denied). 5 분 간격으로 6 번까지 다시 시도
  for try in 1 2 3 4 5 6; do
    if mkdir -p "$FINAL" "$L" 2>/dev/null; then
      [ -f "$OUT/DONE" ] && find "$FINAL" -name 'ep*.npz' -delete   # 다 끝났으면 앞선 시도의 낱개 npz 는 npz.tar 안에 있다
      cp -a "$OUT/." "$FINAL/" && cp -a "$LOGDIR/." "$L/" && { ok=1; break; }
    fi
    echo "공유 디스크 복사 실패 ($try/6), 5 분 뒤 다시"; sleep 300
  done
  # 노드 로컬 디스크는 메모리(tmpfs)라 복사가 끝난 결과는 지운다. 실패하면 남겨 둔다
  [ $ok = 1 ] && rm -rf "$OUT" "$LOGDIR"
  cp "/local-data/user-data/$USER/job_$SLURM_JOB_ID/slurm/task-${SLURM_ARRAY_TASK_ID}-${SLURM_ARRAY_JOB_ID}.out" \
     "$REPO/logs/task-${SLURM_ARRAY_TASK_ID}-${SLURM_ARRAY_JOB_ID}.out" 2>/dev/null
}
trap copy_back EXIT

# 가중치(약 24 GB)도 노드 로컬 디스크에서 읽는다. 노드마다 한 번만 복사하고 같은 노드의 다른 단위는 그것을 쓴다
# (flock 으로 한 단위만 복사). 로컬 디스크가 모자라거나 복사가 실패하면 공유 디스크의 원본을 그대로 쓴다.
CACHE=/local-data/user-data/$USER/ttt_pretrained
SRC=$(readlink -f "$REPO/pretrained")
if mkdir -p "$CACHE" 2>/dev/null; then
  (
    flock -w 3600 9 || exit 1
    [ -f "$CACHE/.complete" ] && exit 0
    FREE=$(df -BG --output=avail "$CACHE" | tail -1 | tr -dc 0-9)
    [ "${FREE:-0}" -ge 60 ] || { echo "로컬 디스크 여유 ${FREE}G: 복사 안 함"; exit 1; }
    echo "== $(date '+%F %T') 가중치를 $CACHE 로 복사"
    rm -rf "$CACHE/tmp" && mkdir -p "$CACHE/tmp/ckpt" \
      && cp -rL "$SRC/ckpt/LDA-robocasa" "$CACHE/tmp/ckpt/" \
      && cp -rL "$SRC/vlm" "$SRC/dinov3-vits16-pretrain-lvd1689m" "$SRC/grounding-dino-base" "$CACHE/tmp/" \
      && (cd "$CACHE" && rm -rf ckpt vlm dinov3-vits16-pretrain-lvd1689m grounding-dino-base) \
      && (cd "$CACHE/tmp" && mv ckpt vlm dinov3-vits16-pretrain-lvd1689m grounding-dino-base ..) && rmdir "$CACHE/tmp" \
      && date '+%F %T' > "$CACHE/.complete"
  ) 9> "$CACHE/.lock"
fi
if [ -f "$CACHE/.complete" ]; then export TTT_PRETRAINED=$CACHE; else echo "로컬 가중치 없음: 공유 디스크 원본 사용"; fi
echo "   weights=${TTT_PRETRAINED:-$SRC}"
GPU=${CUDA_VISIBLE_DEVICES%%,*}
PORT=$((20000 + SLURM_JOB_ID % 20000))   # 같은 노드의 다른 단위와 포트 · /tmp 뷰 폴더가 겹치지 않게
port_free () {   # 다른 사용자의 프로세스가 쓰고 있으면 다음 번호로 (0.0.0.0 에 묶인 것까지 보려고 ss 로 LISTEN 을 본다)
  ! ss -Htln "sport = :$1" 2>/dev/null | grep -q . && ! (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
for _ in $(seq 1 200); do port_free "$PORT" && break; PORT=$((PORT + 37)); done
count () { find "$1" -name 'ep*.npz' ! -name '*.tmp.npz' 2>/dev/null | wc -l; }

echo "== $(date '+%F %T') host=$(hostname) job=$SLURM_JOB_ID unit=$SLURM_ARRAY_TASK_ID port=$PORT"
echo "   $STAGE $CELL $COND selector=$SELECTOR eps=$EPS bundle=$BUNDLE/$NBUNDLE args=[$ARGS]"
echo "   tasks(${#TASKS[@]}): ${TASKS[*]}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for pass in 1 2; do   # 두 번째는 덜 끝났을 때만 (서버가 죽는 등 일시적 실패 대비)
  [ "$(count "$OUT")" -ge "$WANT" ] && break
  if [ $pass = 2 ]; then   # 첫 번째에서 서버가 포트를 못 잡았을 수 있으니 번호를 바꾼다
    PORT=$((PORT + 1009)); for _ in $(seq 1 200); do port_free "$PORT" && break; PORT=$((PORT + 37)); done
  fi
  echo "== pass $pass $(date '+%F %T') ($(count "$OUT")/$WANT 저장됨) port=$PORT"
  REPO=$REPO OUT=$OUT LOGDIR=$LOGDIR SERVER=guided GR1_PLUS=$SELECTOR GPUS=$GPU SLOTS_PER_GPU=1 BASE_PORT=$PORT EPISODES=$EPS \
    ONLY_TASKS="${TASKS[*]}" GUIDED_ARGS="$ARGS" bash scripts/collect_rollouts.sh
done
N=$(count "$OUT")
echo "== $(date '+%F %T') $N/$WANT  gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
if [ "$N" -ge "$WANT" ]; then
  (cd "$OUT" && find . -name 'ep*.npz' ! -name '*.tmp.npz' | sort | tar -cf npz.tar.tmp -T - && mv npz.tar.tmp npz.tar \
     && find . -name 'ep*.npz' -delete && find . -mindepth 1 -type d -empty -delete && date '+%F %T' > DONE)
  echo "완료: $FINAL"
else
  echo "미완료: $FINAL"; exit 1
fi
