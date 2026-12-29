#!/usr/bin/env bash
# Train and independently replay the S09 A3 candidate models.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
store="$project/persistent/biowm-share"
output="$store/payload/pilot-runs/S09"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-/tmp/biowm-share/runtime/trajectory}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ $# -eq 0 ]]; then
    set -- B03 B05
fi
for method in "$@"; do
    case "$method" in
        B03|B05|B07) ;;
        *) printf 'Unknown S09 A3 method %s\n' "$method" >&2; exit 2 ;;
    esac
done

exec 9>"$output/.a3-paired-h100-coordinator.lock"
flock -n 9
printf '%s\n' "$$" >"$store/s09-a3-h100.pid.tmp"
mv -- "$store/s09-a3-h100.pid.tmp" "$store/s09-a3-h100.pid"
for method in "$@"; do
    if [[ "$method" == B07 ]]; then
        touch -- "$output/A3.B07-h100-requested"
    fi
    (
        primary="$output/a3-paired-${method,,}-h100-v1"
        replay="$primary-replay"
        for trial in "$primary" "$replay"; do
            if [[ ! -s "$trial/summary.json" ]]; then
                printf '%s Starting S09 A3 %s %s\n' "$(date -Is)" "$method" "${trial##*/}"
                "$python" -B -u -m biowm.s09_paired_models --store "$store" --method "$method" --output "$trial"
            fi
        done
        "$python" -B -u - "$output" "$method" "$primary" "$replay" <<'PY'
import sys
from pathlib import Path

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document

output, method, primary, replay = sys.argv[1:]
output, primary, replay = map(Path, (output, primary, replay))
folds = {"1", "2", "3"}
runtime = read_document(primary / "runtime-lock.json")
summary = read_document(primary / "summary.json")
if (summary["source"], summary["task"], summary["methods"], set(summary["folds"])) != ("S09", "A3", [method], folds):
    raise ValueError("The paired run requires the three frozen A3 folds")
if runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"] or not runtime["deterministic_algorithms"]:
    raise ValueError("S09 A3 requires the deterministic H100 runtime")
for name in ("run-spec.json", "runtime-lock.json", "summary.json",
             *(f"fold-{fold}.{suffix}" for fold in sorted(folds) for suffix in ("json", "metrics.json"))):
    if (primary / name).read_bytes() != (replay / name).read_bytes():
        raise ValueError(f"S09 A3 replay differs in {name}")
for fold in sorted(folds):
    name = f"{method}.fold-{fold}.pt"
    if not equal_checkpoint(primary / name, replay / name):
        raise ValueError(f"S09 A3 replay differs in {name}")
    if read_document(primary / f"fold-{fold}.metrics.json")["fold_nmae"] != summary["folds"][fold]:
        raise ValueError(f"S09 A3 summary differs from fold {fold}")
write_json(output / f"A3.{method}-h100-verification.json",
           {"status": "h100_replay_verified", "primary": primary.name, "replay": replay.name, **summary})
print(f"S09 A3 {method} passed independent H100 replay for all three paired folds")
PY
    ) >>"$output/cci-a3-${method,,}-h100.log" 2>&1
done
