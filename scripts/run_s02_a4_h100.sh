#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
payload="$project/persistent/biowm-share/payload"
root="$payload/pilot-runs/S02/a4-observation-update-v1"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}

export PYTHONPATH="$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=("$python" -B -u -m biowm.s02_observation_update --payload "$payload")

mkdir -p "$root"
exec 9>"$root/.cci-queue.lock"
flock -n 9
for lane in primary replay; do
    if [[ ! -s "$root/B03/$lane/summary.json" || ! -s "$root/B05/$lane/summary.json" ]]; then
        "${runner[@]}" --phase "$lane"
    fi
done
"${runner[@]}" --phase publish
"$python" -B -u -m scripts.publish_s02_a4_reference --payload "$payload"
