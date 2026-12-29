#!/usr/bin/env bash
# Run the S13 observation-only candidate and verify an independent H100 replay.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
store="$project/persistent/biowm-share"
payload="$store/payload"
root="$payload/pilot-runs/S13/a1-strain-prefix-candidate-v1"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-"$store/runtime-overlays/trajectory"}
workbook=${BIOWM_WORKBOOK_RUNTIME:-/tmp/biowm-s13-workbook-reader}
export PYTHONPATH="$workbook:$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p "$root"
exec 9>"$root/.cci.lock"
flock -n 9
"$python" -B -u scripts/prepare_s13_strain_prefix.py --payload "$payload" \
    --supplemental "$store/source-audit/S13/Supplemental_data.zip" --output "$root"
for phase in primary replay verify; do
    printf '%s S13 A1 candidate %s\n' "$(date -Is)" "$phase"
    "$python" -B -u -m biowm.s13_strain_prefix --root "$root" --phase "$phase"
done
