#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
if [[ ${1:-} != --plan ]]; then
    bash "$project/RUN_BIOWM.sh" --prepare-only
fi
export PYTHONPATH="/tmp/biowm-share/runtime/trajectory:$project"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$python" -B -u "$project/scripts/run_acp2_h100.py" "$@"
