#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ -f "${AP_RUN_ROOT}/environment/requirements.lock.txt" ]]; then
    echo 'An environment lock already exists. Reuse it; do not upgrade an active experiment.' >&2
    exit 1
fi
if ! command -v conda >/dev/null 2>&1; then
    module load conda/latest
fi
if [[ ! -x "${AP_PYTHON}" ]]; then
    conda create --yes --prefix "${AP_ENV_DIR}" python=3.11 pip
fi
"${AP_PYTHON}" -m pip install "torch==${AP_TORCH_VERSION:-2.10.0}" --index-url "${AP_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
"${AP_PYTHON}" -m pip install -r "${AP_PACKAGE_DIR}/requirements.txt"
"${AP_PYTHON}" -m pip uninstall -y torchao
"${AP_PYTHON}" -m pip check
"${AP_PYTHON}" -m pytest -q "${AP_PACKAGE_DIR}/tests"
# Written last, and only complete: a lock means setup succeeded, so a failed setup can simply be rerun.
AP_LOCK="${AP_RUN_ROOT}/environment/requirements.lock.txt"
"${AP_PYTHON}" -m pip freeze > "${AP_LOCK}.tmp"
mv "${AP_LOCK}.tmp" "${AP_LOCK}"
echo 'Environment prepared. Authenticate once with: source scripts/env.sh; "${AP_ENV_DIR}/bin/hf" auth login'
echo 'For online W&B logging, also run: "${AP_ENV_DIR}/bin/wandb" login'
