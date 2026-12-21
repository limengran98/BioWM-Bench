"""Score and register the two pending simple references on the accepted S09 A1 split."""

import argparse
import fcntl
from math import isclose, isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch

from biowm import prefix_forecast, prefix_models, s09_benchmark, s09_h100
from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.prefix_models import load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s09_h100 import score


RUN = "a1-simple-references-h100-v1"
METHODS = ("mean", "linear_trend")
COUNTS = ("scored_windows", "scored_cells", "windows_without_truth")
LANES = ("primary", "replay")


def training_mean(window):
    history = window.observations
    return {"point": history.new_zeros((len(history), window.times.numel() - window.history_length,
                                        history.shape[-1]))}


def linear_trend(window):
    # Match the frozen reference's count and squared-time denominator floors.
    history = window.observations.double()
    observed = window.observed
    clock = torch.arange(window.times.numel(), dtype=history.dtype, device=history.device)[None, :, None]
    steps, future = clock[:, :window.history_length], clock[:, window.history_length:]
    count = observed.sum(dim=1, keepdim=True).clamp_min(1)
    time_mean = (observed * steps).sum(dim=1, keepdim=True) / count
    visible = torch.where(observed, history, 0.0)
    signal_mean = visible.sum(dim=1, keepdim=True) / count
    variation = torch.where(observed, steps - time_mean, 0.0)
    slope = (variation * visible).sum(dim=1, keepdim=True) / variation.square().sum(dim=1, keepdim=True).clamp_min(1)
    return {"point": signal_mean + slope * (future - time_mean)}


def protocol(payload):
    runs = payload / "runs/S09"
    pilot = payload / "pilot-runs/S09"
    baseline = pilot / "a1-cancer-prefilter-v1"
    manifest = payload / "data/manifests/S09.json"
    acceptance = runs / "a1-acceptance.json"
    proof = read_document(acceptance)
    formal = runs / "a1-b01-b03-h100-v1"
    replay = formal.with_name(formal.name + "-replay")
    spec = read_document(baseline / "run-spec.json")
    original = read_document(formal / "run-spec.json")
    base_sha = digest(baseline / "run-spec.json")
    if ((proof["source"], proof["task"], proof["variant"], proof["independent_replicates"])
            != ("S09", "A1", spec["variant"], 3)
            or proof["baseline_protocol_sha256"] != base_sha
            or proof["acquisition_manifest_sha256"] != digest(manifest)
            or proof["member_sha256"] != spec["file_sha256"]
            or original["baseline_protocol_sha256"] != base_sha
            or original["splits"] != spec["splits"]
            or set(spec["splits"]) != {"1", "2", "3"}):
        raise ValueError("S09 references require the accepted three-fold A1 protocol")
    runtime = read_document(formal / "runtime-lock.json")
    if (runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]
            or not runtime["deterministic_algorithms"]):
        raise ValueError("Expected accepted H100 persistence evidence")
    names = ["run-spec.json", "runtime-lock.json", "summary.json"]
    names.extend(name for fold in spec["splits"] for name in (f"fold-{fold}.json", f"fold-{fold}.metrics.json"))
    if any(digest(formal / name) != digest(replay / name) for name in names):
        raise ValueError("Accepted S09 persistence must independently reproduce")

    data = {}
    for fold, assignment in spec["splits"].items():
        recorded = read_document(formal / f"fold-{fold}.metrics.json")
        previous = baseline / f"fold-{fold}.metrics.json"
        comparison = read_document(previous)
        heldout, = (name for name, role in assignment.items() if role == "test")
        cohort = comparison["acquisition_scores"][heldout]
        if (recorded["fold"] != int(fold)
                or any(recorded[key] != cohort[key] for key in COUNTS)
                or any(recorded[key] != comparison[key] for key in ("train_center", "train_scale"))):
            raise ValueError(f"S09 reference evidence differs on fold {fold}")
        data[fold] = (heldout, recorded, comparison["fold_nmae"])
    if sum(row["scored_windows"] for _, row, _ in data.values()) != proof["scored_windows"]:
        raise ValueError("S09 reference windows do not cover the accepted cohort")
    code = (Path(__file__), *(Path(module.__file__) for module in (s09_h100, s09_benchmark, prefix_models, prefix_forecast)))
    plan = {**spec, "methods": list(METHODS), "baseline_protocol_sha256": base_sha,
            "a1_acceptance_sha256": digest(acceptance), "persistence_run_spec_sha256": digest(formal / "run-spec.json"),
            "persistence_fold_sha256": {fold: digest(formal / f"fold-{fold}.metrics.json") for fold in data},
            "comparison_fold_sha256": {fold: digest(baseline / f"fold-{fold}.metrics.json") for fold in data},
            "scoring_code_sha256": {path.name: digest(path) for path in code}}
    return manifest, baseline, plan, data


def check_result(result, historical, previous):
    values = result["normalized_mae"]
    if (set(values) != {*METHODS, "persistence"} or any(not isfinite(v) or v < 0 for v in values.values())
            or values["persistence"] != historical["fold_nmae"]["persistence"]
            or any(result[key] != historical[key] for key in COUNTS)
            or any(not isclose(values[method], previous[method], rel_tol=1e-6, abs_tol=1e-10) for method in METHODS)):
        raise ValueError(f"S09 simple references differ from the frozen cohort or reference definitions on fold {historical['fold']}")


def run(payload, folder, lane):
    manifest, baseline, plan, data = protocol(payload)
    _, groups, _, frame = load_frozen(Registry.load(), baseline, manifest)
    groups = {group.id: group for group in groups}
    device, lock = runtime_lock("persistence", "cuda")
    write_json(folder / "run-spec.json", plan, freeze=True)
    write_json(folder / "runtime-lock.json", lock, freeze=True)
    folds = {}
    for fold, (heldout, historical, previous) in data.items():
        name = f"fold-{fold}"
        output = folder / f"{name}.metrics.json"
        result = read_document(output) if output.is_file() else None
        if result is None:
            print(f"S09 A1 references {lane} fold {fold} scoring on {lock['cuda']['device_name']}", flush=True)
            result = score(groups[heldout], (training_mean, linear_trend), historical["train_center"],
                           historical["train_scale"], frame, device, methods=(*METHODS, "persistence"))
        check_result(result, historical, previous)
        write_json(output, result, freeze=True)
        write_json(folder / f"{name}.json", read_document(baseline / f"{name}.json"), freeze=True)
        folds[fold] = {method: result["normalized_mae"][method] for method in METHODS}
        print(f"S09 A1 references {lane} fold {fold} matched {result['scored_windows']:,} windows", flush=True)
    write_json(folder / "summary.json", {"source": "S09", "task": "A1", "variant": plan["variant"],
               "methods": list(METHODS), "folds": folds}, freeze=True)


def accept(payload, root):
    _, baseline, plan, data = protocol(payload)
    first, replay = (root / lane for lane in LANES)
    names = ["run-spec.json", "runtime-lock.json", "summary.json"]
    names.extend(name for fold in data for name in (f"fold-{fold}.json", f"fold-{fold}.metrics.json"))
    if any(digest(first / name) != digest(replay / name) for name in names) or read_document(first / "run-spec.json") != plan:
        raise ValueError("S09 simple reference runs do not reproduce")
    lock = read_document(first / "runtime-lock.json")
    if lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"] or not lock["deterministic_algorithms"]:
        raise ValueError("S09 paired scores need a deterministic H100 runtime")
    folds = {}
    for fold, (_, historical, previous) in data.items():
        result = read_document(first / f"fold-{fold}.metrics.json")
        check_result(result, historical, previous)
        if digest(first / f"fold-{fold}.json") != digest(baseline / f"fold-{fold}.json"):
            raise ValueError(f"S09 reference fold {fold} uses different acquisition evidence")
        folds[fold] = {method: result["normalized_mae"][method] for method in METHODS}
    summary = read_document(first / "summary.json")
    if summary != {"source": "S09", "task": "A1", "variant": plan["variant"],
                   "methods": list(METHODS), "folds": folds}:
        raise ValueError("S09 reference summary does not match the paired metrics")
    runs = payload / "runs/S09"
    with TemporaryDirectory(prefix=".s09-reference-evidence-", dir=runs) as scratch:
        registration = []
        for lane, directory in zip(LANES, (first, replay), strict=True):
            staged = Path(scratch) / (RUN if lane == "primary" else RUN + "-replay")
            target = runs / staged.name
            if target.exists():
                if {file.name for file in target.iterdir()} != set(names) or any(
                        digest(target / name) != digest(directory / name) for name in names):
                    raise ValueError(f"S09 references differ in existing formal evidence {target}")
                continue
            staged.mkdir()
            for name in names:
                copyfile(directory / name, staged / name)
            registration.append((staged, target))
        for staged, target in registration:
            staged.rename(target)
    write_json(runs / "a1-simple-references-verification.json",
               {"source": "S09", "task": "A1", "status": "h100_simple_reference_replays_verified",
                "methods": list(METHODS), "run_spec_sha256": digest(first / "run-spec.json"),
                "scored_windows": sum(row["scored_windows"] for _, row, _ in data.values()), "folds": folds}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("phase", choices=(*LANES, "accept"))
    args = parser.parse_args()
    payload = args.payload.resolve()
    root = payload / "pilot-runs/S09" / RUN
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".{args.phase}.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "accept":
            accept(payload, root)
        else:
            folder = root / args.phase
            folder.mkdir(exist_ok=True)
            run(payload, folder, args.phase)


if __name__ == "__main__":
    main()
