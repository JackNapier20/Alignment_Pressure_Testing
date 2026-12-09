#!/usr/bin/env bash
#SBATCH --job-name=abstain-eval
#SBATCH --partition=gpu-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a40
#SBATCH --array=0-3%1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
set -euo pipefail
source scripts/env.sh
# Task 0 is base, task N the Nth seed in the config; keep --array in step with the number of seeds.
"${AP_PYTHON}" src/pipeline.py evaluate --index "${SLURM_ARRAY_TASK_ID}" --split validation
