#!/usr/bin/env bash
# Run the controlled scLAMBDA assay and its independent replay on a visible H100.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
storage="$project/persistent/biowm-share"
run="$storage/payload/runs/O07/b-whole-v1"
source="$storage/runtime-source/B15/a5be849797eb26e098c7002b819a5261f51dbead"
embeddings="$storage/payload/models/pretrained/B15/GPT_3_5_gene_embeddings_3-large.pickle"
checksum=f6678397972a4635e98fb475c0f7dc28012bb20d9ed76b5feb9be74e0d04d8bf
python=${BIOWM_SCLAMBDA_PYTHON:-/tmp/biowm-share/runtime/gears/bin/python}
export PYTHONPATH="$source:$project"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$storage/runtime-cache/B15-numba"
mkdir -p "$NUMBA_CACHE_DIR"

lock="$run/B15-30epoch/runtime-lock.json"
if [[ ! -f $lock ]]; then lock="$run/B15-30epoch-h100-matched/runtime-lock.json"; fi
"$python" -B -c '
from importlib import metadata
import json
import sys

expected = json.load(open(sys.argv[1]))["packages"]
if {package: metadata.version(package) for package in expected} != expected:
    raise RuntimeError("scLAMBDA dependencies differ from the benchmark environment lock")
' "$lock"

log="$run/B15-30epoch-h100-matched.log"
for trial in B15-30epoch-h100-matched B15-30epoch-h100-matched-replay; do
    printf '\nLaunch %s at %s\n' "$trial" "$(date --iso-8601=seconds)" >> "$log"
    "$python" -u -B -c '
import runpy
import torch

visible = (i for i in range(torch.cuda.device_count()) if "H100" in torch.cuda.get_device_name(i))
gpu = next(visible, None)
if gpu is None:
    raise RuntimeError("A CUDA-visible H100 is required for this replay")
torch.cuda.set_device(gpu)
print(torch.cuda.get_device_name(gpu), torch.__version__, flush=True)
runpy.run_module("biowm.o07_sclambda", run_name="__main__")
' --inputs "$run" --output "$run/$trial" --embeddings "$embeddings" --sha256 "$checksum" --device cuda >> "$log" 2>&1
done
