#!/usr/bin/env bash
#SBATCH --job-name=lda-smoke
#SBATCH --partition=A100-80GB
#SBATCH --qos=hpgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=experiments/lda_smoke/slurm-%j.out
# 대안: --partition=A6000 --qos=normal  (또는 L40S / A100-40GB-PCIe)

set -euo pipefail
REPO=/home1/khj20343/TTT_world
cd "$REPO"

source /home1/khj20343/anaconda3/etc/profile.d/conda.sh
conda activate ttt-world

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 대용량은 /home 에 둔다 (레포의 pretrained/ 는 이 경로로의 심볼릭 링크)
WEIGHTS=/home/khj20343/TTT_world/pretrained

python experiments/lda_smoke/smoke_test.py \
  --checkpoint          "$WEIGHTS/ckpt/LDA-robocasa/checkpoints/LDA-robocasa.pt" \
  --base-vlm            "$WEIGHTS/vlm/Qwen3-VL-4B-Instruct" \
  --vision-encoder-path "$WEIGHTS" \
  --view-dir            "$WEIGHTS/ckpt/LDA-robocasa-local"
