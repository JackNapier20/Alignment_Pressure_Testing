#!/usr/bin/env bash
# Source this from the package root, or from the supplied Slurm scripts.
AP_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export AP_PACKAGE_DIR
if [[ ! -f "${AP_PACKAGE_DIR}/configs/local.sh" ]]; then
    echo 'configs/local.sh is missing. Create it with: bash scripts/init_local.sh' >&2
    return 1
fi
source "${AP_PACKAGE_DIR}/configs/local.sh"
if [[ -z "${AP_RUN_ROOT:-}" || -z "${AP_ENV_DIR:-}" || "${AP_RUN_ROOT}" == *YOUR_* || "${AP_ENV_DIR}" == *YOUR_* ]]; then
    echo 'Replace the YOUR_PI/YOUR_USERNAME placeholders in configs/local.sh.' >&2
    return 1
fi
export AP_PYTHON="${AP_ENV_DIR}/bin/python"
export PYTHONPATH="${AP_PACKAGE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${AP_RUN_ROOT}/cache/huggingface}"
export PIP_CACHE_DIR="${AP_RUN_ROOT}/cache/pip"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLCONFIGDIR="${AP_RUN_ROOT}/cache/matplotlib"
export AP_REPORT_TO="${AP_REPORT_TO:-wandb}"
export WANDB_PROJECT="${WANDB_PROJECT:-abstain-pressure}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${AP_RUN_ROOT}/wandb"
export WANDB_CACHE_DIR="${AP_RUN_ROOT}/cache/wandb"
export WANDB_LOG_MODEL="false"
export WANDB_WATCH="false"
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}"
mkdir -p "${AP_RUN_ROOT}/environment" "${HF_HOME}" "${PIP_CACHE_DIR}" "${AP_RUN_ROOT}/logs"
