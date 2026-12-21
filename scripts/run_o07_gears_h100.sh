#!/usr/bin/env bash
# Reproduce both controlled GEARS graph variants on a visible H100.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
storage="$project/persistent/biowm-share"
run="$storage/payload/runs/O07/b-whole-v1"
assets="$storage/payload/models/pretrained"
source="$storage/runtime-source/B12/f374e43e197b295016d80395d7a54ddb81cc6769"
python=${BIOWM_GEARS_PYTHON:-/tmp/biowm-share/runtime/gears/bin/python}
export PYTHONPATH="$source:$project"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$storage/runtime-cache/B12-numba"
mkdir -p "$NUMBA_CACHE_DIR"

for variant in B12 B12-default-go; do
    if [[ $variant == B12 ]]; then
        graph="$assets/B14/author_prior/data/graphs/go/go_top_50.csv"
        checksum=ad469c852ba9b8b5489749c7987467687aa566598fc0706fd7232aa27edce27b
    else
        graph="$assets/B12/go_essential_all.tar.gz"
        checksum=98a14a60e8b76f76fd172570d023a6036775f151604ec01340b3fec7d36693da
    fi
    log="$run/$variant-h100.log"
    for trial in "$variant-h100" "$variant-h100-replay"; do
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
runpy.run_module("biowm.o07_gears", run_name="__main__")
' --inputs "$run" --output "$run/$trial" --go-graph "$graph" --go-sha256 "$checksum" --device cuda >> "$log" 2>&1
    done
done
