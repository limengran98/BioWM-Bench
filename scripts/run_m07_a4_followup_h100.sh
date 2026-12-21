#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
default_trajectory=/tmp/biowm-share/runtime/trajectory
module=biowm.m07_a4_followup
if [[ ${1:-} == --b07 ]]; then
    default_trajectory="$project/persistent/biowm-share/runtime-overlays/trajectory"
    module=scripts.run_m07_b07_a4
    shift
fi
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-"$default_trajectory"}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$python" -B -u -m "$module" --payload "$project/persistent/biowm-share/payload" "$@"
