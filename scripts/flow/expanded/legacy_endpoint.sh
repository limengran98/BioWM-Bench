#!/usr/bin/env bash
# State and CPA need distinct Python interpreters and CUDA package overlays.
set -euo pipefail
P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$P/../.."
S=$PWD/persistent/biowm-share
runner="$P/expanded/legacy_endpoint.py"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
status=0
PYTHONPATH="$S/runtime-cache/state-h100/cuda-site:$S/runtime-source/B13/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src:$P/src" \
    bash RUN_BIOWM.sh --python state -- -u "$runner" B13 "$@" || status=1
runtime=${BIOWM_RUNTIME_ROOT:-/tmp/biowm-share/runtime}
read -r sha _ < "$S/runtime-cache/cpa-h100/o10-recovery-site.tar.gz.sha256"
[[ $sha =~ ^[a-f0-9]{64}$ ]]
recovery="$runtime/cpa-h100-recovery-$sha/site"
[[ -d "$recovery" ]] || { echo "Missing original CPA dependency overlay: $recovery" >&2; status=1; }
NUMBA_CACHE_DIR="$P/expanded/legacy_endpoint/numba" \
    PYTHONPATH="$S/runtime-cache/cpa-h100/cuda-site:$recovery:$P/src" \
    bash RUN_BIOWM.sh --python cpa -- -u "$runner" B11 "$@" || status=1
PYTHONPATH="$P/src" bash RUN_BIOWM.sh -- -u "$runner" verify "$@" || status=1
exit "$status"
