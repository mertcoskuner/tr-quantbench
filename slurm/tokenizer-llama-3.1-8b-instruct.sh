#!/bin/bash
#SBATCH --job-name=trqb_tokenizer-llama-3.1-8b-instruct
#SBATCH --output=logs/tokenizer-llama-3.1-8b-instruct.out
#SBATCH --error=logs/tokenizer-llama-3.1-8b-instruct.err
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
python main.py --task tokenizer --model llama-3.1-8b-instruct
