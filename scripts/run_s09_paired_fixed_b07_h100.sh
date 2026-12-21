#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
store="$project/persistent/biowm-share"
pilot="$store/payload/pilot-runs/S09"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-/tmp/biowm-share/runtime/trajectory}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

exec 9>"$pilot/.a3-paired-h100-coordinator.lock"
flock -n 9
touch -- "$pilot/A3.B07-fixed-h100-requested"
(
    primary="$pilot/a3-knot-b07-h100-v1"
    runner=("$python" -B -u -m biowm.s09_a3_fixed_h100 --store "$store")
    for output in "$primary" "$primary-replay"; do
        if [[ ! -s "$output/summary.json" ]]; then
            printf '%s Starting S09 A3 fixed-grid B07 %s\n' "$(date -Is)" "${output##*/}"
            "${runner[@]}" --output "$output"
        fi
    done
    "${runner[@]}" --verify
    "$python" -B -u -m scripts.publish_s09_a3 --store "$store" --fixed-b07
) >>"$pilot/cci-a3-b07-fixed-h100.log" 2>&1
