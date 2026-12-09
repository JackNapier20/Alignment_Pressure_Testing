#!/usr/bin/env bash
#SBATCH --job-name=abstain-prepare
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -euo pipefail
source scripts/env.sh
"${AP_PYTHON}" src/pipeline.py prepare
