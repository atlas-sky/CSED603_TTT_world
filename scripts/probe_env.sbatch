#!/usr/bin/env bash
#SBATCH --job-name=seg-probe
#SBATCH --partition=A100-80GB
#SBATCH --qos=hpgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm-%j.out
set -uo pipefail
cd /home1/khj20343/TTT_world
MUJOCO_GL=egl /home1/khj20343/anaconda3/envs/robocasa-gr1/bin/python \
  experiments/probe_all_conditions.py 2>&1 \
  | grep -viE "robosuite WARNING|mimicgen|libEGL warning"
