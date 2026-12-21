#!/usr/bin/env bash
# Run the O03 B endpoint transport comparisons and independently replay each fold.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
storage="$project/persistent/biowm-share"
inputs="$storage/payload/runs/O03/b-untargeted-v1"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-"$storage/runtime-overlays/trajectory"}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

test -s "$inputs/run-spec.json"
if [[ $# -eq 0 ]]; then
    set -- B09 B10
fi
for method in "$@"; do
    if [[ $method != B09 && $method != B10 ]]; then
        printf 'O03 B endpoint transport supports B09 and B10. Received %s\n' "$method" >&2
        exit 2
    fi
done

run_method() (
    method=$1
    exec 9>"$inputs/.$method-shared-flow-coordinator.lock"
    flock -n 9 || exit 1
    case $method in
        B09) libraries="$storage/runtime-source/B09/ba55e8ddecfb74874047517952ab799326b4126d" ;;
        B10) libraries="$storage/runtime-source/B10/4e79ada3ce96feeb3f51ba02c7d999e095eaf7e8:$storage/runtime-overlays/mioflow" ;;
    esac
    export PYTHONPATH="$libraries:$trajectory:$project"
    runner=("$python" -B -u -m biowm.o03_b_flows --method "$method" --inputs "$inputs")
    for phase in primary replay verify; do
        printf '%s O03 B %s %s\n' "$(date -Is)" "$method" "$phase"
        "${runner[@]}" --phase "$phase" || exit
    done
)

failed=0
for method in "$@"; do
    log="$inputs/cci-${method,,}-shared-flow.log"
    if ! run_method "$method" >> "$log" 2>&1; then
        printf 'O03 B %s has an error in %s\n' "$method" "$log" >&2
        failed=1
    fi
done
exit "$failed"
