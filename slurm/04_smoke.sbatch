#!/usr/bin/env bash
#SBATCH --job-name=abstain-smoke
#SBATCH --partition=gpu-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a40
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
set -euo pipefail
source scripts/env.sh
# Stops after update 2, saves optimizer/RNG state, resumes to update 6, then quick-evaluates.
"${AP_PYTHON}" src/pipeline.py smoke
