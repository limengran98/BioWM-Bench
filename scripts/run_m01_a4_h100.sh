#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
store="$project/persistent/biowm-share"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-"$store/runtime-overlays/trajectory"}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

prefix="$store/payload/pilot-runs/M01/cci-a4-origin-frame-h100"
if [[ $# -eq 1 && $1 == --b07 ]]; then
    prefix="$store/payload/pilot-runs/M01/cci-a4-origin-frame-b07-h100"
fi
mkdir -p -- "${prefix%/*}"
exec 9>"$prefix.lock"
flock -n 9
printf '%s\n' "$$" > "$prefix.pid"
if [[ $# -eq 1 && $1 == --b07 ]]; then
    exec "$python" -B -u -m scripts.run_m01_a4_b07 --payload "$store/payload"
fi
"$python" -B -u -m scripts.run_m01_a4 --payload "$store/payload" --methods B01 B02 B03 B05 B06
"$python" -B -u -m scripts.run_m01_a4_b04 --payload "$store/payload"
"$python" -B -u -m scripts.run_m01_a4_b08 --payload "$store/payload"
