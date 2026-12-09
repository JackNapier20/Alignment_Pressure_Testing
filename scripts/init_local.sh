#!/usr/bin/env bash
# Write configs/local.sh once, from your Unity storage directory.
#   bash scripts/init_local.sh                       detect /work/<pi group>/<user>
#   bash scripts/init_local.sh /work/pi_x/your_dir   use this directory
# Slurm accounts are not configured here: jobs use your default PI account.
set -euo pipefail
AP_PACKAGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
AP_TARGET="${AP_PACKAGE}/configs/local.sh"
AP_WORK="${AP_WORK_BASE:-/work}"
AP_USER="${USER:-$(id -un)}"
if [[ -e "${AP_TARGET}" ]]; then
    echo "configs/local.sh already exists; left unchanged:" >&2
    grep -E '^export AP_(RUN_ROOT|ENV_DIR)=' "${AP_TARGET}" >&2 || true
    exit 1
fi
AP_STORAGE="${1:-}"
if [[ -z "${AP_STORAGE}" ]]; then
    AP_EXISTING=()
    AP_CREATABLE=()
    for AP_GROUP in $(id -Gn); do
        [[ "${AP_GROUP}" == pi_* ]] || continue
        if [[ -d "${AP_WORK}/${AP_GROUP}/${AP_USER}" ]]; then
            if [[ -w "${AP_WORK}/${AP_GROUP}/${AP_USER}" ]]; then AP_EXISTING+=("${AP_WORK}/${AP_GROUP}/${AP_USER}"); fi
        elif [[ -d "${AP_WORK}/${AP_GROUP}" && -w "${AP_WORK}/${AP_GROUP}" ]]; then
            AP_CREATABLE+=("${AP_WORK}/${AP_GROUP}/${AP_USER}")
        fi
    done
    if [[ ${#AP_EXISTING[@]} -eq 1 ]]; then
        AP_STORAGE="${AP_EXISTING[0]}"
    elif [[ ${#AP_EXISTING[@]} -eq 0 && ${#AP_CREATABLE[@]} -eq 1 ]]; then
        AP_STORAGE="${AP_CREATABLE[0]}"
    else
        echo 'Could not choose one storage directory. Rerun with the one you want:' >&2
        for AP_DIR in ${AP_EXISTING[@]+"${AP_EXISTING[@]}"} ${AP_CREATABLE[@]+"${AP_CREATABLE[@]}"}; do
            echo "  bash scripts/init_local.sh ${AP_DIR}" >&2
        done
        echo '  bash scripts/init_local.sh /work/<pi group>/<your directory>' >&2
        exit 1
    fi
fi
AP_STORAGE="${AP_STORAGE%/}"
if [[ "${AP_STORAGE}" != /* || ! "${AP_STORAGE}" =~ ^[A-Za-z0-9_./-]+$ ]]; then
    echo "Use an absolute path of letters, digits, '_', '.', '-' and '/': ${AP_STORAGE}" >&2
    exit 1
fi
mkdir -p "${AP_STORAGE}"
if [[ ! -w "${AP_STORAGE}" ]]; then
    echo "Not writable: ${AP_STORAGE}" >&2
    exit 1
fi
sed "s#/work/YOUR_PI/YOUR_USERNAME#${AP_STORAGE}#" "${AP_PACKAGE}/configs/local.example.sh" > "${AP_TARGET}.tmp"
mv "${AP_TARGET}.tmp" "${AP_TARGET}"
echo 'Wrote configs/local.sh:'
grep -E '^export AP_(RUN_ROOT|ENV_DIR)=' "${AP_TARGET}"
