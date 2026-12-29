#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
payload="$project/persistent/biowm-share/payload"
root="$payload/pilot-runs/O09/d-discovery-v1"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
export PYTHONPATH="$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$root"
exec 9>"$root/.cci-queue.lock"
flock -n 9
for phase in freeze primary replay verify; do
    "$python" -B -u -m biowm.o09_discovery --payload "$payload" --phase "$phase"
done
