#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
store="$project/persistent/biowm-share"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-"$store/runtime-overlays/trajectory"}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

prefix="$store/payload/pilot-runs/M02/cci-a4-origin-frame-h100"
mkdir -p -- "${prefix%/*}"
exec 9>"$prefix.lock"
flock -n 9
printf '%s\n' "$$" > "$prefix.pid"
exec "$python" -B -u -m scripts.run_m02_a4 --payload "$store/payload" "$@"
