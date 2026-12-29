#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
payload="$project/persistent/biowm-share/payload"
batch="$payload/pilot-runs/O09/c-fixed-reveal-plates-v1"
image_python="$project/../miniconda3/envs/ops-image/bin/python"
gpu_python="$project/../miniconda3/envs/ops-reporter/bin/python"
membership="$payload/data/manifests/O09.frozen-plate-membership.json"

mkdir -p "$batch"
exec 9> "$batch/.cci-queue.lock"
flock -n 9

if [[ ! -f "$batch/verification.json" ]]; then
    "$image_python" -B -u scripts/prepare_tahoe_feedback.py --payload "$payload" --output "$batch"
    for fold in "$batch"/folds/plate*; do
        for phase in primary replay; do
            if [[ ! -f "$fold/$phase/summary.json" ]]; then
                "$gpu_python" -B -u -m biowm.o09_feedback --inputs "$fold/inputs" --output "$fold/$phase"
            fi
        done
    done
fi

"$gpu_python" -B -m biowm.o09_feedback --verify-batch "$batch" --frozen-membership "$membership"
