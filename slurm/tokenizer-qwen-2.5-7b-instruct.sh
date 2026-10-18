#!/bin/bash
#SBATCH --job-name=trqb_tokenizer-qwen-2.5-7b-instruct
#SBATCH --output=logs/tokenizer-qwen-2.5-7b-instruct.out
#SBATCH --error=logs/tokenizer-qwen-2.5-7b-instruct.err
#SBATCH --time=00:30:00
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail
# Run from the directory the job was submitted from (repo root).
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
# Activate your environment first (see README), e.g.:
#   pip install -r requirements.txt   (CUDA 11.8 hosts: see README)
python main.py --task tokenizer --model qwen-2.5-7b-instruct
