#!/usr/bin/env bash
#SBATCH --job-name=attn-dyn
#SBATCH --partition=A100-80GB
#SBATCH --qos=hpgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm-%j.out
# static / dynamic 마스킹에서 DiT·VLM 어텐션이 어떻게 달라지는지.
# Stage A 는 시뮬레이터가 필요 없다(고정 마스크) — 같은 env 안에서 순차 실행.
set -uo pipefail
cd /home1/khj20343/TTT_world
PY=/home1/khj20343/anaconda3/envs/ttt-world/bin/python

echo "===== Stage A: 프레임별 static/dynamic 입력 생성 (robocasa-gr1 env) ====="
MUJOCO_GL=egl /home1/khj20343/anaconda3/envs/robocasa-gr1/bin/python \
  experiments/dyn_stage_a_inputs.py 2>&1 \
  | grep -viE "robosuite (WARNING|INFO)|mimicgen|libEGL warning|UserWarning|logger.warn"

echo "===== Stage B: 어텐션 추출 ====="
ATTN_IN=/home/khj20343/TTT_world/results/attn_dyn \
ATTN_CONDS=none,static,dynamic \
ATTN_BLOCKS=0,4,8,12,15 \
ATTN_TAG=_dyn \
$PY experiments/attn_stage_b_extract.py 2>&1 \
  | grep -viE "Loading checkpoint shards|NVML|warnings.warn"
