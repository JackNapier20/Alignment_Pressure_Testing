#!/usr/bin/env bash
#SBATCH --job-name=abstain-label
#SBATCH --partition=gpu-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a40
#SBATCH --array=0-1%1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
set -euo pipefail
source scripts/env.sh
AP_SPLITS=(pool_a validation)
"${AP_PYTHON}" src/pipeline.py label "${AP_SPLITS[${SLURM_ARRAY_TASK_ID}]}"
