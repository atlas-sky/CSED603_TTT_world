#!/usr/bin/env bash
#SBATCH --job-name=attn-probe
#SBATCH --partition=A100-80GB
#SBATCH --qos=hpgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm-%j.out
# 마스킹 조건별 내부 어텐션 시각화 (2단계, 같은 GPU 노드에서 순차 실행):
#   Stage A (robocasa-gr1 env): 같은 장면에 각 마스크를 적용한 입력 생성
#   Stage B (ttt-world env):    VLM(Qwen3-VL) + MM-DiT 어텐션 추출
set -uo pipefail
cd /home1/khj20343/TTT_world

echo "===== Stage A: 마스킹 입력 생성 ====="
MUJOCO_GL=egl /home1/khj20343/anaconda3/envs/robocasa-gr1/bin/python \
  experiments/attn_stage_a_inputs.py 2>&1 \
  | grep -viE "robosuite (WARNING|INFO)|mimicgen|libEGL warning|UserWarning|logger.warn"

echo "===== Stage B: 어텐션 추출 ====="
/home1/khj20343/anaconda3/envs/ttt-world/bin/python \
  experiments/attn_stage_b_extract.py 2>&1 \
  | grep -viE "Loading checkpoint shards|NVML|warnings.warn"
