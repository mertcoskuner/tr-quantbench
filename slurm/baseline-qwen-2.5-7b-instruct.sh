#!/bin/bash
#SBATCH --job-name=trqb_baseline-qwen-2.5-7b-instruct
#SBATCH --output=logs/baseline-qwen-2.5-7b-instruct.out
#SBATCH --error=logs/baseline-qwen-2.5-7b-instruct.err
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:rtx_a5000:1

set -euo pipefail
# Run from the directory the job was submitted from (repo root).
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
# Activate your environment first (see README), e.g.:
#   pip install -r requirements.txt   (CUDA 11.8 hosts: see README)
python scripts/check_cuda_env.py
python main.py --task baseline --model qwen-2.5-7b-instruct --evaluations belebele perplexity mmlu
