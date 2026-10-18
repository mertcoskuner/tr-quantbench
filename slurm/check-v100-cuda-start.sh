#!/bin/bash
#SBATCH --job-name=trqb_check-v100-cuda-start
#SBATCH --output=logs/check-v100-cuda-start.out
#SBATCH --error=logs/check-v100-cuda-start.err
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:tesla_v100:1

set -euo pipefail
# Run from the directory the job was submitted from (repo root).
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
# Activate your environment first (see README), e.g.:
#   pip install -r requirements.txt   (CUDA 11.8 hosts: see README)
python scripts/check_cuda_env.py
