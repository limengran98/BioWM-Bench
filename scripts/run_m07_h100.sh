#!/usr/bin/env bash
# Resume M07 A1 primary and replay folds as separate H100 processes.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
payload="$project/persistent/biowm-share/payload"
output="$payload/runs/M07"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
default_trajectory=/tmp/biowm-share/runtime/trajectory
if [[ ${1:-} == --b07-trial ]]; then
    default_trajectory="$project/persistent/biowm-share/runtime-overlays/trajectory"
fi
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-"$default_trajectory"}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

[[ $# -gt 0 ]] || { printf 'Usage: %s B01 [B02 ... B08]\n' "$0" >&2; exit 2; }
mkdir -p "$output"
baseline="$output/a1-b01-h100-v1/run-spec.json"
if [[ $1 == --b07-trial ]]; then
    [[ $# -eq 2 ]] || { printf 'Usage: %s --b07-trial primary|replay\n' "$0" >&2; exit 2; }
    case $2 in
        primary) trial="$output/a1-b07-h100-v1" ;;
        replay) trial="$output/a1-b07-h100-v1-replay" ;;
        *) printf 'Unknown M07 B07 trial %s\n' "$2" >&2; exit 2 ;;
    esac
    printf '%s M07 B07 %s\n' "$(date -Is)" "${trial##*/}"
    exec "$python" -B -u -m biowm.m07_h100_resume --manifest "$payload/data/manifests/M07.json" \
         --method B07 --baseline "$baseline" --output "$trial"
fi
for method in "$@"; do
    [[ $method =~ ^B0[1-8]$ ]] || { printf 'Unknown method %s\n' "$method" >&2; exit 2; }
    (
        flock -n 9 || { printf 'M07 %s already has a coordinator\n' "$method"; exit 1; }
        set -- --manifest "$payload/data/manifests/M07.json" --method "$method"
        if [[ $method != B01 ]]; then
            set -- "$@" --baseline "$baseline"
        fi
        primary="$output/a1-${method,,}-h100-v1"
        for trial in "$primary" "$primary-replay"; do
            printf '%s M07 %s %s\n' "$(date -Is)" "$method" "${trial##*/}"
            "$python" -B -u -m biowm.m07_h100 "$@" --output "$trial"
        done
    ) 9>"$output/.${method,,}-coordinator.lock" >>"$output/cci-a1-${method,,}-h100.log" 2>&1
done
