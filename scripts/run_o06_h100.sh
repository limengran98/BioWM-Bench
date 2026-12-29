#!/usr/bin/env bash
# Run O06 A2 methods in their pinned CUDA environments, with an independent replay.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
storage="$project/persistent/biowm-share"
source_root="$storage/runtime-source"
runtime=${BIOWM_RUNTIME_ROOT:-/tmp/biowm-share/runtime}
inputs="$storage/payload/runs/O06/a2-endpoint-pool-v1"
base_python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-"$storage/runtime-overlays/trajectory"}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

test -s "$inputs/run-spec.json"
log_root="$inputs"
origin_root="$storage/payload/pilot-runs/a2-o04-o06-matched-origins-v1"
matched_origins=false
state_multi_origins=false
if [[ "${1:-}" == --matched-origins ]]; then
    shift
    if [[ $# -eq 0 ]]; then
        set -- B11 B13
    fi
    for method in "$@"; do
        if [[ "$method" != B11 && "$method" != B13 ]]; then
            printf 'Matched origins support B11 and B13. Received %s\n' "$method" >&2
            exit 2
        fi
    done
    matched_origins=true
    log_root="$origin_root"
    mkdir -p "$log_root"
elif [[ "${1:-}" == --state-multi-origins ]]; then
    if [[ $# -ne 1 ]]; then
        printf 'The multi-origin training comparison runs B13.\n' >&2
        exit 2
    fi
    set -- B13
    state_multi_origins=true
    log_root="$origin_root/state-multi-origin"
    mkdir -p "$log_root"
fi
exec 9>"$log_root/.cci-h100-coordinator.lock"
flock -n 9
score_matched_origins() {
    local method=$1 python=$2 lane name
    local evidence="$log_root/$method"
    for lane in primary replay; do
        if [[ ! -s "$evidence/$lane/summary.json" ]]; then
            printf '%s O04/O06 A2 %s matched origins %s\n' "$(date -Is)" "$method" "$lane"
            "$python" -B -u -m scripts.compare_o04_o06_a2_origins --runs "$storage/payload/runs" \
                --method "$method" --output "$evidence/$lane" || return
        fi
    done
    for name in run-spec.json runtime-lock.json summary.json O04.fold-{5760,7200}.metrics.json O06.fold-{360,960}.metrics.json; do
        cmp "$evidence/primary/$name" "$evidence/replay/$name" || return
    done
    printf '%s O04/O06 A2 %s matched origins independently reproduced\n' "$(date -Is)" "$method"
}

fit_state_origins() {
    local python=$1 lane
    for lane in primary replay; do
        if [[ ! -s "$log_root/$lane/summary.json" ]]; then
            printf '%s O04/O06 A2 State multi-origin %s\n' "$(date -Is)" "$lane"
            "$python" -B -u -m scripts.fit_o04_o06_state_origins --runs "$storage/payload/runs" \
                --reference "$origin_root/B13" --output "$log_root/$lane" || return
        fi
    done
    "$python" -B -u -m scripts.verify_forecast_information "$origin_root" --o04-o06-state
}

run_method() {
    local method=$1 python=$base_python libraries trial digest
    case $method in
        B09)
            libraries="$source_root/B09/ba55e8ddecfb74874047517952ab799326b4126d:$trajectory"
            ;;
        B10)
            libraries="$source_root/B10/4e79ada3ce96feeb3f51ba02c7d999e095eaf7e8:$storage/runtime-overlays/mioflow:$trajectory"
            ;;
        B11)
            python="$runtime/cpa/bin/python"
            read -r digest _ < "$storage/runtime-cache/cpa-h100/o10-recovery-site.tar.gz.sha256" || return
            libraries="$storage/runtime-cache/cpa-h100/cuda-site:$runtime/cpa-h100-recovery-$digest/site"
            export NUMBA_CACHE_DIR="$storage/runtime-cache/cpa-h100/numba"
            ;;
        B13)
            python="$runtime/state/bin/python"
            libraries="$storage/runtime-cache/state-h100/cuda-site:$source_root/B13/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src"
            ;;
        *)
            printf 'Unknown O06 method %s\n' "$method" >&2
            return 2
            ;;
    esac
    export PYTHONPATH="$libraries:$project"
    if "$matched_origins"; then
        score_matched_origins "$method" "$python"
        return
    fi
    if "$state_multi_origins"; then
        fit_state_origins "$python"
        return
    fi
    for trial in "$method-h100" "$method-h100-replay"; do
        printf '%s O06 %s\n' "$(date -Is)" "$trial"
        "$python" -B -u -m biowm.o06_h100 --method "$method" --inputs "$inputs" --output "$inputs/$trial" || return
    done
}

failed=0
for method in "$@"; do
    if ! run_method "$method" >> "$log_root/cci-${method,,}-h100.log" 2>&1; then
        printf '%s O06 %s ended with an error. See the method log.\n' "$(date -Is)" "$method" >&2
        failed=1
    fi
done
exit "$failed"
