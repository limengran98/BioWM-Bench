"""Score only B07 A4 replay fold 1 while CCI's legacy scorer works on fold 2."""

import argparse
import fcntl
from importlib import metadata
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep

from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.s02_benchmark import digest
from scripts.run_s08_a4 import (LANES, RUN, VARIANT, PreoriginAcquisition, Registry, load_frozen, runtime_lock,
                               score_fold, weights_for)
from scripts.s08_a4_parallel_state import PROJECT, owner_identity


def fold_one_plan(stage, baseline, original, weights):
    legacy = read_document(stage / "fold-2.run-spec.json")
    code = (PROJECT / "scripts/run_s08_a4.py", *(PROJECT / "biowm" / name for name in (
            "s08_benchmark.py", "prefix_forecast.py", "trajectory_models.py", "s04_a4.py", "s02_observation_update.py")))
    checkpoints = {fold: {lane: digest(path) for lane, path in lanes.items()} for fold, lanes in weights.items()}
    if ((legacy["source"], legacy["task"], legacy["variant"], legacy["method"]) != ("S08", "A4", VARIANT, "B07")
            or legacy["baseline_protocol_sha256"] != digest(baseline / "run-spec.json")
            or legacy["scoring_code_sha256"] != {path.name: digest(path) for path in code}
            or legacy["splits"] != {"2": original["splits"]["2"]}
            or legacy["checkpoint_sha256"] != {"2": checkpoints["2"]}):
        raise ValueError("S08 A4 fold 2 does not match the legacy scorer and the verified A1 inputs")
    return {**legacy, "splits": {"1": original["splits"]["1"]}, "checkpoint_sha256": {"1": checkpoints["1"]}}


def score_replay(payload, stage):
    baseline = payload / "runs/S08/a1-nuclear-prefix-v1"
    original = read_document(baseline / "run-spec.json")
    expected, weights, norms = weights_for(baseline, original, "B07")
    plan = fold_one_plan(stage, baseline, original, weights)
    device, lock = runtime_lock("B07", "cuda")
    lock["packages"].update({name: metadata.version(name) for name in expected["packages"].keys() - lock["packages"].keys()})
    if lock != expected or any(read_document(stage / lane / "runtime-lock.json") != lock for lane in LANES):
        raise ValueError("S08 A4 parallel replay requires the frozen H100 runtime")
    registry = Registry.load()
    frozen, groups, splits, frame = load_frozen(registry, baseline, payload / "data/manifests/S08.json")
    if splits["1"] != plan["splits"]["1"] or (frame, frozen["history_frames"], frozen["horizon_frames"],
            frozen["stride_frames"]) != tuple(plan[key] for key in (
                "frame_minutes", "history_frames", "forecast_frames", "stride_frames")):
        raise ValueError("S08 A4 parallel replay inputs differ from the fold plan")
    if owner_identity(payload, stage) is None:
        raise SystemExit("S08 A4 legacy scorer has reached the fold transition")
    plan_path = stage / "fold-1.run-spec.json"
    with TemporaryDirectory(dir=stage) as folder:
        candidate = Path(folder) / plan_path.name
        write_json(candidate, plan)
        try:
            os.link(candidate, plan_path)
        except FileExistsError:
            if candidate.read_bytes() != plan_path.read_bytes():
                raise ValueError("S08 A4 parallel replay found a different fold 1 plan") from None
    groups = [PreoriginAcquisition(group.id, group.cell_ids, group.first_minute, group.values) for group in groups]
    score_fold(registry, groups, frame, device, "B07", "replay", "1", weights["1"]["replay"], norms["1"],
               plan_path, stage / "replay/fold-1.json")


def parallel_replay(payload, stage, overlay, lock):
    owner = owner_identity(payload, stage)
    if owner is None or (stage / "replay/fold-1.json").is_file():
        return
    with subprocess.Popen([sys.executable, "-B", "-u", "-m", "scripts.run_s08_a4_b07_parallel",
                           "--payload", str(payload), "--worker", str(os.getpid())], cwd=overlay,
                          pass_fds=(lock.fileno(),)) as child:
        try:
            while True:
                try:
                    if child.wait(timeout=5):
                        raise RuntimeError("S08 A4 parallel replay exited before publishing its score")
                    return
                except subprocess.TimeoutExpired:
                    if owner_identity(payload, stage) != owner:
                        print("S08 A4 parallel replay yielding at the fold transition; saved acquisitions remain available",
                              flush=True)
                        return
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    payload = args.payload.resolve()
    stage = payload / "pilot-runs/S08" / RUN / "B07/ready-folds"
    if args.worker is not None:
        def stop_if_orphaned():
            while os.getppid() == args.worker:
                sleep(1)
            os.kill(os.getpid(), signal.SIGTERM)

        Thread(target=stop_if_orphaned, daemon=True).start()
        score_replay(payload, stage)
        return
    overlay = payload.parent / "runtime-overlays/s08-a4-acquisition-resume"

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with (stage / ".parallel-replay-fold-1.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        parallel_replay(payload, stage, overlay, lock)


if __name__ == "__main__":
    main()
