#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
# Run after offline jobs have finished, from a node that can reach W&B; login first.
while IFS= read -r -d '' AP_OFFLINE_RUN; do
    WANDB_MODE=online "${AP_ENV_DIR}/bin/wandb" sync "${AP_OFFLINE_RUN}"
done < <(find "${WANDB_DIR}" -type d -name 'offline-run-*' -print0)
