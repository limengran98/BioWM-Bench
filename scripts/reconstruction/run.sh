#!/usr/bin/env bash
# From the project root. A second invocation can set BIOWM_AUDIT for an independent output.
set -euo pipefail
export PYTHONPATH=".:persistent/biowm-share/runtime-overlays/trajectory${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export BIOWM_AUDIT="${BIOWM_AUDIT:-reports/reconstruction}"
mkdir -p "$BIOWM_AUDIT"
run_audit_module() {
    python3 -u -m "scripts.reconstruction.$1" "${@:2}"
}
run_audit_module forecast S08 &
s08_pid=$!
run_audit_module timing --workers "${TIMING_WORKERS:-10}" &
timing_pid=$!
printf '%s\n' S09 M03 M07 M02 S01 S02 S04 S05 S06 S07 M01 M05 | xargs -P 5 -n 1 python3 -u -m scripts.reconstruction.forecast
run_audit_module paired
run_audit_module populations
run_audit_module transfer
wait "$timing_pid"
run_audit_module direct &
direct_pid=$!
run_audit_module schedules
wait "$direct_pid"
wait "$s08_pid"
run_audit_module summarize
run_audit_module budgets
run_audit_module geometry
run_audit_module energy_terms
run_audit_module uncertainty
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/biowm-reconstruction-mpl}"
run_audit_module figures
run_audit_module verify
