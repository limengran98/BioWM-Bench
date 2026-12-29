#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
payload="$project/persistent/biowm-share/payload"
root="$payload/pilot-runs/M07/a4-origin-frame-v1"
module=biowm.m07_a4
if [[ ${1:-} == B03 ]]; then
    root="$payload/pilot-runs/M07/a4-b03-origin-frame-v1"
    module=biowm.m07_a4_b03
    shift
fi
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-/tmp/biowm-share/runtime/trajectory}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p "$root"
exec 9>"$root/.cci-queue.lock"
flock -n 9
runner=("$python" -B -u -m "$module" --payload "$payload")
if [[ $# -gt 0 ]]; then
    "${runner[@]}" "$@"
    exit
fi
for lane in primary replay; do
    if [[ ! -s "$root/$lane/summary.json" ]]; then
        "${runner[@]}" --phase "$lane"
    fi
done
"${runner[@]}" --phase publish
