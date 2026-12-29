#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=${BIOWM_EFFECT_CACHE:-/tmp/biowm-effects/predictions}
run_lane() {
    local family pid
    local -a jobs=()
    for family in cpa state pulse gears scnode mioflow txpert sclambda; do
        BIOWM_EFFECT_CACHE="$2" BIOWM_EFFECT_LANE="$1" bash scripts/specificity/run_family.sh "$family" &
        jobs+=("$!")
    done
    for pid in "${jobs[@]}"; do wait "$pid"; done
}
if [[ ${1:-} != --replay-only ]]; then
    run_lane primary "$base"
    python3 -m scripts.specificity.score
    python3 -m scripts.specificity.permutation
    python3 -m scripts.specificity.target_mask
    python3 -m scripts.specificity.overview
    python3 reports/exploratory/transfer_zero_check.py
    python3 reports/exploratory/s02_pattern_check.py
fi
run_lane replay "$base-replay"
python3 -m scripts.specificity.check_replays "$base-replay"
