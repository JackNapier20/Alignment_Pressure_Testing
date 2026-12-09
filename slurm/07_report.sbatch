#!/usr/bin/env bash
#SBATCH --job-name=abstain-report
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
source scripts/env.sh
"${AP_PYTHON}" src/pipeline.py report
