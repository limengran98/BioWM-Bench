#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
storage="$project/persistent/biowm-share"
payload="$storage/payload"
runs="$payload/pilot-runs/O09"
task=${1:-B}
extra=()
case "$task" in
    B)
        root="$runs/b13-state-known-plate-v1"
        reference="$runs/b-known-condition-plate-folds-v1"
        module=biowm.o09_b13
        ;;
    B-all-eligible)
        task=B
        root="$runs/b13-state-all-eligible-plate-v1"
        reference="$runs/b-known-condition-plate-all-eligible-v1"
        module=biowm.o09_b_all_eligible
        extra=(--method B13 --parent-reference "$runs/b-known-condition-plate-folds-v1")
        ;;
    C)
        root="$runs/c13-state-fixed-reveal-v1"
        reference="$runs/c-fixed-reveal-plates-v1"
        module=biowm.o09_c13
        ;;
    *)
        printf 'Expected Tahoe State task B, C, or B-all-eligible. Received %s\n' "$task" >&2
        exit 2
        ;;
esac
membership="$payload/data/manifests/O09.frozen-plate-membership.json"
python="${BIOWM_RUNTIME_ROOT:-/tmp/biowm-share/runtime}/state/bin/python"
source_dir="$storage/runtime-source/B13/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src"
cuda_site="$storage/runtime-cache/state-h100/cuda-site"

mkdir -p "$root"
exec 9> "$root/.cci-queue.lock"
flock -n 9

if [[ ! -f "$root/verification.json" ]]; then
    "$project/../miniconda3/envs/ops-image/bin/python" -B -u scripts/prepare_tahoe_state.py \
        --payload "$payload" --reference "$reference" --output "$root" --task "$task"
fi

export PYTHONPATH="$cuda_site:$source_dir:$project"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=("$python" -B -u -m "$module" --root "$root" --reference "$reference" --frozen-membership "$membership" "${extra[@]}")

if [[ ! -f "$root/verification.json" ]]; then
    for phase in primary replay; do
        if [[ ! -f "$root/$phase/summary.json" ]]; then
            "${runner[@]}" --phase "$phase"
        fi
    done
fi
"${runner[@]}" --phase verify
