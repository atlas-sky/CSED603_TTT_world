#!/usr/bin/env bash
#SBATCH --job-name=fill-choice
#SBATCH --partition=A6000,L40S,A100-40GB-PCIe
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=logs/slurm-%j.out
set -uo pipefail
cd /home1/khj20343/TTT_world
MUJOCO_GL=egl /home1/khj20343/anaconda3/envs/robocasa-gr1/bin/python \
  experiments/probe_mask_fill_choice.py 2>&1 \
  | grep -viE "robosuite (WARNING|INFO)|mimicgen|libEGL warning|UserWarning|logger.warn"
