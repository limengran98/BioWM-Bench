#!/bin/bash
set -eu
P=${BIOWM_SHARE:-"$PWD/persistent/biowm-share"}
E=${BIOWM_RUNTIME_ROOT:-/tmp/biowm-share/runtime}
S=$P/runtime-source
export PYTHONPATH=$PWD PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=${TMPDIR:-/tmp}/biowm-effects/mpl NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/biowm-effects/numba
python=python3
family=$1
shift
case "$family" in
state) python=$E/state/bin/python; export PYTHONPATH=$PWD:$(echo "$S"/B13/*/src); ids="216 224 228 231 232 234";;
cpa) python=$E/cpa/bin/python; export PYTHONPATH=$PWD:$(echo "$E"/cpa-h100-recovery-*/site); ids="214 221 227 229 230 233";;
pulse) ids="219 220";;
scnode) export PYTHONPATH=$PWD:$(echo "$S"/B09/*):$P/runtime-overlays/trajectory; ids=212;;
mioflow) export PYTHONPATH=$PWD:$(echo "$S"/B10/*):$P/runtime-overlays/mioflow:$P/runtime-overlays/trajectory; ids=213;;
gears) python=$E/gears/bin/python; export PYTHONPATH=$PWD:$(echo "$S"/B12/*); ids="215 222 223";;
txpert) python=$E/txpert/bin/python; export PYTHONPATH=$PWD:$(echo "$S"/B14/*); export LD_LIBRARY_PATH="$(dirname "$(which python3)")/../lib:${LD_LIBRARY_PATH:-}"; ids="217 225";;
sclambda) python=$E/gears/bin/python; export PYTHONPATH=$PWD:$(echo "$S"/B15/*); ids="218 226";;
*) exit 2;;
esac
exec "$python" -B -u -m scripts.specificity.replay $ids "$@"
