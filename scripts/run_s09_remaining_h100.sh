#!/usr/bin/env bash
# Run the remaining S09 A1 candidates and verify each independent replay.
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
storage="$project/persistent/biowm-share"
payload="$storage/payload"
output="$payload/pilot-runs/S09"
python=${BIOWM_BASE_PYTHON:-"$project/../miniconda3/envs/ops-reporter/bin/python"}
trajectory=${BIOWM_TRAJECTORY_RUNTIME:-/tmp/biowm-share/runtime/trajectory}
export PYTHONPATH="$trajectory:$project" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

exec 9>"$output/.a1-remaining-h100-coordinator.lock"
flock -n 9
run_method() {
    local method=$1 trial primary replay
    primary="a1-${method,,}-h100-v1"
    replay="$primary-replay"
    printf '%s Preparing S09 %s on CCI %s\n' "$(date -Is)" "$method" "$(hostname)"
    if [[ ! -s $output/$primary/summary.json ]]; then
        "$python" -B - "$method" <<'PY' || return
import sys

import numpy as np
import torch

from biowm.bergen_benchmark import train_windows
from biowm.grouped_prefix import Acquisition
from biowm.prefix_models import runtime_lock, train_data
from biowm.registry import Registry
from biowm.s09_h100 import score

method = sys.argv[1]
device, runtime = runtime_lock(method, "cuda")
values = np.random.default_rng(12).normal(size=(4, 12, 1)).astype(np.float32)
values[0, -4:] = np.nan
group = Acquisition("smoke", ("1", "2", "3", "4"), 0, values)
center, scale = np.array([0.0]), np.array([1.0])
window, labels = train_data([group], center, scale, 6, device)
results = []
for _ in range(2):
    np.random.seed(23)
    torch.manual_seed(23)
    model = Registry.load().initialize_trajectory(method, observations=1, actions=0, outputs=1).to(device)
    train_windows(model, window, labels, seed=23, batch_size=4)
    report = score(group, (model.eval(),), center, scale, 6, device, methods=(method, "persistence"))
    if (report["scored_windows"], report["windows_without_truth"]) != (3, 1):
        raise ValueError("Unexpected S09 CUDA smoke-test cohorts")
    results.append((report, tuple(parameter.detach().cpu() for parameter in model.parameters())))
if results[0][0] != results[1][0] or any(not torch.equal(a, b) for a, b in zip(results[0][1], results[1][1], strict=True)):
    raise ValueError(f"{method} does not replay exactly on the H100 smoke test")
print(f"{method} CUDA training and scoring replayed on {runtime['cuda']['device_name']}", flush=True)
PY
    fi
    for trial in "$primary" "$replay"; do
        if [[ ! -s $output/$trial/summary.json ]]; then
            printf '%s Running S09 %s %s\n' "$(date -Is)" "$method" "$trial"
            "$python" -B -u -m biowm.s09_h100_resume --method "$method" \
                --manifest "$payload/data/manifests/S09.json" --baseline "$output/a1-cancer-prefilter-v1" \
                --output "$output/$trial" || return
        fi
    done
    "$python" -B - "$output" "$method" "$primary" "$replay" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import sys

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document

output = Path(sys.argv[1])
method, first, replay = sys.argv[2:]
primary = output / first
repeated = output / replay
for name in ("run-spec.json", "runtime-lock.json", "summary.json", *(f"fold-{fold}.metrics.json" for fold in (1, 2, 3))):
    if read_document(primary / name) != read_document(repeated / name):
        raise ValueError(f"{method} replay differs in {name}")
for fold in (1, 2, 3):
    name = f"fold-{fold}.pt"
    if not equal_checkpoint(primary / name, repeated / name):
        raise ValueError(f"{method} replay checkpoint differs in fold {fold}")
runtime = read_document(primary / "runtime-lock.json")
summary = read_document(primary / "summary.json")
if set(summary["folds"]) != {"1", "2", "3"} or runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]:
    raise ValueError(f"Incomplete H100 evidence for {method}")
write_json(output / f"A1.{method}-h100-verification.json", {"status": "h100_replay_verified", "method": method,
           "verified_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "primary": first, "replay": replay, **summary})
print(f"S09 A1 {method} independently verified across all three H100 folds", flush=True)
PY
}

run_lane() {
    local method log failed=0
    for method in "$@"; do
        log="$output/cci-a1-${method,,}-h100.log"
        if ! run_method "$method" >> "$log" 2>&1; then
            printf '%s %s stopped with an error; inspect %s\n' "$(date -Is)" "$method" "$log" >&2
            failed=1
        fi
    done
    return "$failed"
}

for method in B02 B06 B07 B08; do
    printf '%s queued on CCI H100\n' "$(date -Is)" >> "$output/cci-a1-${method,,}-h100.log"
done
run_lane B02 B08 &
first=$!
run_lane B06 B07 &
second=$!
result=0
wait "$first" || result=1
wait "$second" || result=1
exit "$result"
