#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
storage="$project/persistent/biowm-share"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-"$storage/runtime-overlays/trajectory"}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ $# -eq 0 ]]; then
    set -- S02-B01 S04-B01 S04-B08
fi
for item in "$@"; do
    case $item in
        S02-B01|S04-B01|S04-B08) ;;
        *) printf 'Unknown A4 replay %s\n' "$item" >&2; exit 2 ;;
    esac
done

run_case() (
    item=$1
    source=${item%-*}
    method=${item#*-}
    folder="$storage/payload/pilot-runs/$source/a4-additional-h100-v1/$method"
    mkdir -p "$folder"
    exec 9>"$folder/.cci-coordinator.lock"
    flock -n 9 || exit 1
    for phase in primary replay verify; do
        printf '%s A4 %s %s\n' "$(date -Is)" "$item" "$phase"
        "$python" -B -u -m biowm.a4_missing_methods --payload "$storage/payload" --case "$item" --phase "$phase" || exit
    done >> "$folder/cci.log" 2>&1
)

failed=0
for item in "$@"; do
    if ! run_case "$item"; then
        printf 'A4 %s has an error. See its CCI log.\n' "$item" >&2
        failed=1
    fi
done
exit "$failed"
