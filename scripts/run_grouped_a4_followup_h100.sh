#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
store="$project/persistent/biowm-share"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-"$store/runtime-overlays/trajectory"}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

prefix="$store/cci-grouped-a4-followup-h100"
wait_for_s06_b07=no
if [[ $# -eq 1 && $1 == --wait-for-s06-b07 ]]; then
    prefix="$store/cci-s06-b07-a4-followup-h100"
    wait_for_s06_b07=yes
    set -- S06/B07
fi
if [[ $# -eq 0 ]]; then
    set -- S07/B02 S06/B02 S07/B03 S06/B03 S07/B04 S06/B04 S07/B05 S06/B05 \
           S07/B01 S06/B01 S07/B08 S06/B08 S07/B07
fi
for item in "$@"; do
    case $item in
        S0[67]/B0[1-578]) ;;
        *) printf 'Unknown grouped A4 replay %s\n' "$item" >&2; exit 2 ;;
    esac
done

exec 9>"$prefix.lock"
flock -n 9
printf '%s\n' "$$" > "$prefix.pid"
if [[ $wait_for_s06_b07 == yes ]]; then
    "$python" -B -u -m scripts.run_s06_b07_a4_followup --payload "$store/payload"
    exit
fi
failed=0
for item in "$@"; do
    source=${item%/*}
    method=${item#*/}
    printf '%s %s A4 %s started\n' "$(date -Is)" "$source" "$method"
    if "$python" -B -u -m scripts.run_grouped_a4_followup --payload "$store/payload" --source "$source" --method "$method"; then
        printf '%s %s A4 %s passed\n' "$(date -Is)" "$source" "$method"
    else
        printf '%s %s A4 %s failed\n' "$(date -Is)" "$source" "$method" >&2
        failed=1
    fi
done
exit "$failed"
