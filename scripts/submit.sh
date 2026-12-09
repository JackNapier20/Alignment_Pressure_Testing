#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ $# -lt 1 ]]; then
    echo 'Usage: bash scripts/submit.sh slurm/01_prepare.sbatch [sbatch options]' >&2
    exit 2
fi
AP_JOB_FILE="$1"
shift
cd "${AP_PACKAGE_DIR}"
sbatch --chdir="${AP_PACKAGE_DIR}" --output="${AP_RUN_ROOT}/logs/%x-%A_%a.out" \
       --error="${AP_RUN_ROOT}/logs/%x-%A_%a.err" "$@" "${AP_JOB_FILE}"
