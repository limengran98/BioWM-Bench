#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
base_python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
if [[ ${1:-} != --plan && ${1:-} != --handoff-local && ${1:-} != --recover-historical ]]; then
    bash "$project/RUN_BIOWM.sh" --prepare-only
fi
export PYTHONPATH="/tmp/biowm-share/runtime/trajectory:$project"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$base_python" -B -u "$project/scripts/run_acp_h100.py" "$@"
