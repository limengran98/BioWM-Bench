set -eu
X=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
P=$(dirname "$X")
cd "$P/../.."
CF_ENV=${CF_ENV:-$P/.cellflow}
export PYTHONPATH="$P/src:$X" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export DEVO_PRED_BATCH=2048 DEVO_FM_STEPS=100 XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-$P/cache/jax}
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.4
unset CF_MULTI
base=(bash RUN_BIOWM.sh -- -u)
case "$1" in
  devo) py=("${base[@]}");;
  cellflow) py=("$CF_ENV/bin/python" -u);;
  *) exit 2;;
esac
mkdir -p "$X/logs" "$X/status"
