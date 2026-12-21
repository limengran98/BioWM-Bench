#!/usr/bin/env bash
# Run the frozen CPA, State, or TxPert experiment and its independent replay.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
storage="$project/persistent/biowm-share"
runs="$storage/payload/runs"
source_root="$storage/runtime-source"
base_environment=${BIOWM_RUNTIME_ROOT:-/tmp/biowm-share/runtime}

case ${1:-} in
    B11)
        environment=cpa
        module=biowm.o08_cpa
        run="$runs/O08/b-combinations-v1"
        variant=B11-controlled
        source="$source_root/B11/fbd7c0250edc23eff003a10c99655579c53afd63"
        options=(--inputs "$run" --source "$source")
        torch_version=2.0.0+cu118
        ;;
    B13)
        environment=state
        module=biowm.o10_benchmark
        run="$runs/O10/b-controlled-donor-v1"
        variant=B13
        source="$source_root/B13/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src"
        options=(--state-inputs "$run")
        torch_version=2.7.1+cu118
        ;;
    B14)
        environment=txpert
        module=biowm.o07_txpert
        run="$runs/O07/b-whole-v1"
        variant=B14-public-go
        source="$source_root/B14/08d82eea86746b044cf7531f4ec8c5f60e1cb73f"
        options=(--inputs "$run" --graph-dir "$storage/payload/models/pretrained/B14/author_prior/data/graphs"
                 --graph-sha256 ad469c852ba9b8b5489749c7987467687aa566598fc0706fd7232aa27edce27b)
        torch_version=2.6.0+cu118
        conda_root=${BIOWM_CONDA_ROOT:-"$(dirname "$project")/miniconda3"}
        if [[ -z ${LD_LIBRARY_PATH:-} && -d $conda_root ]]; then
            export LD_LIBRARY_PATH="$conda_root/pkgs/libexpat-2.8.5-hd2095e1_0/lib:$conda_root/pkgs/openssl-3.6.5-h781a0a9_0/lib:$conda_root/lib"
        fi
        ;;
    *)
        printf 'Usage: %s B11|B13|B14 [O07|O09 [B|C|B-all-eligible]]\n' "$0" >&2
        exit 2
        ;;
esac

reference_run="$run"
reference_variant="$variant"
device_options=(--device cuda)
if [[ ${2:-} == O07 && ( $1 == B11 || $1 == B13 ) && $# == 2 ]]; then
    module=biowm.o07_known_models
    run="$runs/O07/b-whole-known-target-v1"
    variant="$1"
    options=(--method "$1" --inputs "$run" --source "$source")
    device_options=()
    exec 9>"$run/.$variant-h100-coordinator.lock"
    flock -n 9
elif [[ ${2:-} == O09 && $1 == B11 && ( $# == 2 || ( $# == 3 && ( $3 == B || $3 == C || $3 == B-all-eligible ) ) ) ]]; then
    tahoe_task=${3:-B}
    if [[ $tahoe_task == C ]]; then
        module=biowm.o09_c11
        run="$storage/payload/pilot-runs/O09/c11-cpa-fixed-reveal-v1"
    elif [[ $tahoe_task == B-all-eligible ]]; then
        module=biowm.o09_b_all_eligible
        run="$storage/payload/pilot-runs/O09/b11-cpa-all-eligible-plate-v1"
    else
        module=biowm.o09_b11
        run="$storage/payload/pilot-runs/O09/b11-cpa-known-plate-v1"
    fi
    mkdir -p "$run"
    exec 9>"$run/.cci-queue.lock"
    flock -n 9
elif [[ $# != 1 ]]; then
    printf 'O07 supports B11 and B13. O09 supports B11 on tasks B, C, and B-all-eligible.\n' >&2
    exit 2
fi

python="$base_environment/$environment/bin/python"
overlay="$storage/runtime-overlays/$environment-h100"
cuda_site="$storage/runtime-cache/$environment-h100/cuda-site"
mkdir -p "$cuda_site"
# Use CUDA libraries from the overlay and keep the frozen environment's other dependencies.
for entry in "$overlay"/*; do
    case ${entry##*/} in
        torch|torch-*.dist-info|functorch|torchgen|nvidia|nvidia_*.dist-info|triton|triton-*.dist-info|\
        torchvision|torchvision-*.dist-info|torchvision.libs|torchaudio|torchaudio-*.dist-info|torchaudio.libs|\
        torch_scatter|torch_scatter-*.dist-info|torch_scatter.libs)
            ln -sfn -- "$entry" "$cuda_site/${entry##*/}"
            ;;
    esac
done
dependency_site=
if [[ ( $module == biowm.o07_known_models || $module == biowm.o09_b11 || $module == biowm.o09_c11 || $module == biowm.o09_b_all_eligible ) && $environment == cpa ]]; then
    cache="$storage/runtime-cache/cpa-h100"
    read -r archive_sha _ < "$cache/o10-recovery-site.tar.gz.sha256"
    [[ $archive_sha =~ ^[a-f0-9]{64}$ ]]
    recovery="$base_environment/cpa-h100-recovery-$archive_sha"
    (
        flock 8
        if [[ ! -e $recovery ]]; then
            (cd "$cache" && sha256sum -c o10-recovery-site.tar.gz.sha256)
            stage=$(mktemp -d "$base_environment/.cpa-h100-recovery.XXXXXXXX")
            trap 'rm -rf -- "$stage"' EXIT
            tar -xzf "$cache/o10-recovery-site.tar.gz" -C "$stage"
            test -d "$stage/site"
            mv -- "$stage" "$recovery"
        fi
        test -d "$recovery/site"
    ) 8>"$base_environment/.cpa-h100-recovery.lock"
    dependency_site=":$recovery/site"
fi
export PYTHONPATH="$cuda_site$dependency_site:$source:$project"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$storage/runtime-cache/$environment-h100/numba"
mkdir -p "$NUMBA_CACHE_DIR"

if [[ $module == biowm.o09_b11 || $module == biowm.o09_c11 || $module == biowm.o09_b_all_eligible ]]; then
    payload="$storage/payload"
    extra=()
    if [[ $tahoe_task == C ]]; then
        reference="$payload/pilot-runs/O09/c-fixed-reveal-plates-v1"
        state_inputs="$payload/pilot-runs/O09/c13-state-fixed-reveal-v1"
    elif [[ $tahoe_task == B-all-eligible ]]; then
        reference="$payload/pilot-runs/O09/b-known-condition-plate-all-eligible-v1"
        state_inputs="$payload/pilot-runs/O09/b13-state-all-eligible-plate-v1"
        extra=(--method B11 --parent-reference "$payload/pilot-runs/O09/b-known-condition-plate-folds-v1")
        tahoe_task=B
    else
        reference="$payload/pilot-runs/O09/b-known-condition-plate-folds-v1"
        state_inputs="$payload/pilot-runs/O09/b13-state-known-plate-v1"
    fi
    runner=("$python" -B -u -m "$module" --root "$run" --reference "$reference" --state-inputs "$state_inputs"
        --source "$source" --frozen-membership "$payload/data/manifests/O09.frozen-plate-membership.json" "${extra[@]}")
    if [[ ! -f "$run/verification.json" ]]; then
        env -u PYTHONPATH "$project/../miniconda3/envs/ops-image/bin/python" -B -u "$project/scripts/prepare_tahoe_cpa.py" \
            --payload "$payload" --reference "$reference" --state-inputs "$state_inputs" --output "$run" --task "$tahoe_task" >> "$run/cci.log" 2>&1
        for phase in primary replay; do
            if [[ ! -f "$run/$phase/summary.json" ]]; then
                "${runner[@]}" --phase "$phase" >> "$run/cci.log" 2>&1
            fi
        done
    fi
    "${runner[@]}" --phase verify >> "$run/cci.log" 2>&1
    exit
fi

original_lock="$reference_run/$reference_variant/runtime-lock.json"
if [[ ! -f $original_lock ]]; then
    original_lock="$reference_run/$reference_variant-h100/runtime-lock.json"
fi

log="$run/$variant-h100.log"
for trial in "$variant-h100" "$variant-h100-replay"; do
    printf '\nLaunch %s at %s\n' "$trial" "$(date --iso-8601=seconds)" >> "$log"
    "$python" -u -B -c '
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import runpy
import sys

import torch

module, version, lock_path, *arguments = sys.argv[1:]
lock = json.loads(Path(lock_path).read_text())
if lock.get("python", platform.python_version()) != platform.python_version():
    raise RuntimeError("The Python version differs from the frozen run")
packages = lock.get("packages", {k: v for k, v in lock.items() if k not in {"device", "cuda"}})
extras = {"torch": version}
if module == "biowm.o08_cpa" or (module == "biowm.o07_known_models" and version == "2.0.0+cu118"):
    extras["torchaudio"] = "2.0.1+cu118"
if module == "biowm.o07_txpert":
    extras.update({"torch-scatter": "2.1.2+pt26cu118", "torchvision": "0.21.0+cu118"})
for name, expected in (packages | extras).items():
    if metadata.version(name) != expected:
        raise RuntimeError(f"The frozen run requires {name}=={expected}")
if torch.__version__ != version or torch.version.cuda != "11.8":
    raise RuntimeError("The pinned PyTorch CUDA build is required")
gpu = next((i for i in range(torch.cuda.device_count()) if "H100" in torch.cuda.get_device_name(i)), None)
if gpu is None:
    raise RuntimeError("A CUDA-visible H100 is required")
torch.cuda.set_device(gpu)
print(torch.cuda.get_device_name(gpu), torch.__version__, flush=True)
sys.argv = [module, *arguments]
runpy.run_module(module, run_name="__main__")
' "$module" "$torch_version" "$original_lock" "${options[@]}" --output "$run/$trial" "${device_options[@]}" >> "$log" 2>&1
done

if [[ $module == biowm.o07_known_models ]]; then
    "$python" -B -m "$module" --method "$1" --inputs "$run" --verify-replay >> "$log" 2>&1
elif [[ -f $run/$variant/summary.json ]]; then
    env PYTHONPATH="$project" python3 -B -m biowm.gpu_migration --method "$1" \
        --cpu "$run/$variant" --gpu "$run/$variant-h100" --output "$run/$variant-h100-comparison.json" >> "$log" 2>&1
fi
