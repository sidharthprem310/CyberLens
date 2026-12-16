#!/bin/bash
#SBATCH --job-name=CyberLens_ADVNN
#SBATCH --output=logs/cyberlens_%j.out
#SBATCH --error=logs/cyberlens_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -euo pipefail

mkdir -p logs artifacts
source cyberlens_env/bin/activate

echo "Job: ${SLURM_JOB_ID:-interactive}"
nvidia-smi || true

python -u src/train_adv_nn.py \
  --data data/raw/CIC_UNSW_NB15.csv \
  --target label \
  --epochs 50 \
  --batch-size 1024 \
  --seed 42 \
  --eval-epsilons 0.025 0.05 0.10

echo "CyberLens training completed."
