#!/usr/bin/env bash
# Score each completed primary or replay fit with the same origin-view noise.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-/tmp/biowm-share/runtime/trajectory}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

payload="$project/persistent/biowm-share/payload"
output="$payload/pilot-runs/M07/a4-b08-matched-noise-v1"
[[ -s "$output/primary/fold-1.json" ]] || { printf '%s\n' 'The B08 first-fold scoring receipt is required.' >&2; exit 2; }
exec 9>"$output/.coordinator.lock"
flock -n 9
for lane in primary replay; do
    for fold in {1..7}; do
        if [[ ! -s "$output/$lane/fold-$fold.json" ]]; then
            printf '%s Waiting for M07 B08 %s fold %s to score A4\n' "$(date -Is)" "$lane" "$fold"
            "$python" -B -u -m biowm.m07_b08_a4 --payload "$payload" --fold "$fold" --lane "$lane" --wait
        fi
    done
done
