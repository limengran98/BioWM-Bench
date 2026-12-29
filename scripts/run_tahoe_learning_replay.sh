#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
payload="$project/persistent/biowm-share/payload"
runs="$payload/pilot-runs/O09"
if [[ $# -gt 0 ]]; then
    for method in "$@"; do
        if [[ $method != B11 && $method != B13 ]]; then
            printf 'Tahoe D model backends are B11 and B13. Received %s\n' "$method" >&2
            exit 2
        fi
    done
    storage="$project/persistent/biowm-share"
    runtime=${BIOWM_RUNTIME_ROOT:-/tmp/biowm-share/runtime}
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    for method in "$@"; do
        (
            if [[ $method == B11 ]]; then
                python="$runtime/cpa/bin/python"
                read -r sha _ <"$storage/runtime-cache/cpa-h100/o10-recovery-site.tar.gz.sha256"
                [[ $sha =~ ^[a-f0-9]{64}$ ]]
                test -d "$runtime/cpa-h100-recovery-$sha/site"
                export PYTHONPATH="$storage/runtime-cache/cpa-h100/cuda-site:$runtime/cpa-h100-recovery-$sha/site:$project"
                export NUMBA_CACHE_DIR="$storage/runtime-cache/cpa-h100/numba"
            else
                python="$runtime/state/bin/python"
                export PYTHONPATH="$storage/runtime-cache/state-h100/cuda-site:$storage/runtime-source/B13/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src:$project"
            fi
            root="$runs/d-model-learning-${method,,}-v1"
            mkdir -p "$root"
            exec 9>"$root/.cci-queue.lock"
            flock -n 9
            runner=("$python" -B -u -m biowm.o09_d_models --root "$root" --payload "$payload" --method "$method")
            if [[ ! -f "$root/verification.json" ]]; then
                for lane in primary replay; do
                    if [[ ! -f "$root/$lane/scores.json" ]]; then
                        "${runner[@]}" --phase "$lane"
                    fi
                done
            fi
            "${runner[@]}" --phase verify
        )
    done
    exit
fi

batch="$runs/d-fixed-measured-learning-v1"
runner=("$project/../miniconda3/envs/ops-reporter/bin/python" -B -u -m biowm.o09_learning_replay
    --root "$batch" --source "$runs/c-fixed-reveal-plates-v1"
    --frozen-membership "$payload/data/manifests/O09.frozen-plate-membership.json")

mkdir -p "$batch"
exec 9> "$batch/.cci-queue.lock"
flock -n 9

if [[ ! -f "$batch/verification.json" ]]; then
    "${runner[@]}" --phase freeze
    for phase in primary replay; do
        if [[ ! -f "$batch/$phase/scores.json" ]]; then
            "${runner[@]}" --phase "$phase"
        fi
    done
fi

"${runner[@]}" --phase verify
