#!/usr/bin/env bash
#SBATCH --job-name=abstain-final
#SBATCH --partition=gpu-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a40
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
set -euo pipefail
source scripts/env.sh
# Refuses to run unless pipeline.py freeze-final has frozen the completed Base/SFT-only scope.
"${AP_PYTHON}" src/pipeline.py label test
AP_NAMES="$("${AP_PYTHON}" src/pipeline.py names)"
for AP_NAME in ${AP_NAMES}; do
    "${AP_PYTHON}" src/pipeline.py evaluate --name "${AP_NAME}" --split test
done
"${AP_PYTHON}" src/report.py --root "${AP_RUN_ROOT}" \
    --config "${AP_EXPERIMENT_CONFIG:-${AP_PACKAGE_DIR}/configs/experiment.json}" --split test
