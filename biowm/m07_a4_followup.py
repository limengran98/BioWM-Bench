"""Evaluate M07 B05 and B06 on the accepted origin-frame reveal protocol."""

import argparse
from datetime import datetime, timezone
import fcntl
from math import isclose, isfinite
from os import getpid
from pathlib import Path
from statistics import mean, stdev
from time import sleep

import torch

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .m07_a4 import (CONVERSION, FOLDS, LANES, VARIANT, VIEWS, a1_run, adapter,
                     check_interface, frozen_persistence, frozen_predictor, weight_name)
from .m07_benchmark import M07
from .prefix_forecast import normalization
from .prefix_models import runtime_lock
from .registry import Registry
from .s02_benchmark import digest
from .s09_h100 import score


METHODS = ("B05", "B06")
METRICS = {fold: f"fold-{fold}.metrics.json" for fold in FOLDS}
TOLERANCE = 1e-12


def freeze(payload, root, reference, proof, method, groups):
    primary = a1_run(payload, method, "primary")
    a1 = read_document(primary / "run-spec.json")
    a4 = read_document(reference)
    reference_sha = digest(reference)
    if (proof["status"] != "h100_observation_update_replays_verified" or proof["run_spec_sha256"] != reference_sha
            or (a4["source"], a4["task"], a4["variant"], a4["conversion"]) != ("M07", "A4", VARIANT, CONVERSION)
            or (a1["source"], a1["task"], a1["methods"]) != ("M07", "A1", [method])
            or any(a1[key] != a4[key] for key in ("baseline_protocol_sha256", "splits", "history_frames", "horizon_frames"))
            or set(a4["splits"]) != set(FOLDS) or M07().assignments(groups) != a4["splits"]):
        raise ValueError(f"M07 {method} A4 requires the accepted acquisition folds and origin-frame protocol")
    sources = (*a1["source_code_sha256"], "m07_a4.py", Path(__file__).name)
    hashes = {name: digest(Path(__file__).with_name(name)) for name in sources}
    if any(hashes[name] != value for name, value in a1["source_code_sha256"].items()):
        raise ValueError(f"M07 {method} A1 source differs from its run specification")
    plan = {key: a4[key] for key in ("source", "task", "variant", "conversion", "track", "version", "splits",
                                     "history_frames", "horizon_frames", "reveal_minutes", "baseline_protocol_sha256")}
    plan.update(methods=[method], original_a4_protocol_sha256=reference_sha,
                original_a4_receipt_sha256=digest(reference.parent.parent / "a4-acceptance.json"),
                a1_protocol_sha256=digest(primary / "run-spec.json"),
                a1_runtime_sha256=digest(primary / "runtime-lock.json"),
                primary_checkpoint_sha256={fold: digest(primary / weight_name(method, fold)) for fold in FOLDS},
                primary_metric_sha256={fold: digest(primary / name) for fold, name in METRICS.items()},
                source_code_sha256=hashes)
    write_json(root / "run-spec.json", plan, freeze=True)
    return plan


def fit_evidence(payload, plan, method, fold, lane):
    primary, run = (a1_run(payload, method, name) for name in ("primary", lane))
    metric, weights = METRICS[fold], weight_name(method, fold)
    if lane == "replay" and not (run / metric).is_file():
        return None
    if (digest(run / "run-spec.json") != plan["a1_protocol_sha256"]
            or digest(run / "runtime-lock.json") != plan["a1_runtime_sha256"]
            or digest(primary / weights) != plan["primary_checkpoint_sha256"][fold]
            or digest(run / metric) != plan["primary_metric_sha256"][fold]):
        raise ValueError(f"M07 {method} A1 input differs from the frozen evidence on {lane} fold {fold}")
    pointer = f"fold-{fold}.json"
    if lane == "replay" and ((primary / pointer).read_bytes() != (run / pointer).read_bytes()
                             or not equal_checkpoint(primary / weights, run / weights)):
        raise ValueError(f"M07 {method} A1 replay differs on fold {fold}")
    return run


def evaluate(groups, assignments, fold, method, run, original, registry, device):
    train = [group for group in groups if assignments[group.id] == "train"]
    heldout, = (group for group in groups if assignments[group.id] == "test")
    center, scale = normalization(train)
    weights = torch.load(run / weight_name(method, fold), map_location="cpu", weights_only=True)
    if (weights["method"], weights["fold"], weights["feature_center"], weights["feature_scale"]) != (
            method, int(fold), center.tolist(), scale.tolist()):
        raise ValueError(f"M07 {method} A4 checkpoint normalization differs on fold {fold}")
    model = registry.initialize_trajectory(method, observations=1, actions=0, outputs=1).to(device).eval()
    model.load_state_dict(weights["state_dict"])
    labels = tuple(f"{label}.{view}" for label in (method, "persistence") for view in VIEWS)
    result = score(heldout, (frozen_predictor(model), model, frozen_persistence), center, scale,
                   M07.frame_minutes, device, methods=labels)
    scores = result.pop("normalized_mae")
    previous = read_document(run / METRICS[fold])
    expected = {f"{method}.updated": previous["fold_nmae"][method],
                **{f"persistence.{view}": original["scores"]["persistence"][view] for view in VIEWS}}
    if (heldout.id != original["acquisition"] or result["windows_without_truth"] != 0
            or any(result[key] != original[key] or result[key] != previous[key]
                   for key in ("scored_cells", "scored_windows"))
            or any(not isfinite(value) for value in scores.values())
            or any(not isclose(scores[key], value, rel_tol=0, abs_tol=TOLERANCE) for key, value in expected.items())):
        raise ValueError(f"M07 {method} A4 cohort, complete-view A1 score or persistence differs on fold {fold}")
    paired = {label: {view: scores[f"{label}.{view}"] for view in VIEWS} for label in (method, "persistence")}
    for row in paired.values():
        row["update_gain"] = row["frozen"] - row["updated"]
    return {**result, "fold": int(fold), "acquisition": heldout.id, "scores": paired}


def verify(payload, root, plan, method, runtime):
    primary, replay = (root / lane for lane in LANES)
    if any((primary / name).read_bytes() != (replay / name).read_bytes() for name in METRICS.values()):
        raise ValueError(f"M07 {method} A4 independent H100 replay differs")
    first_fit, replay_fit = (a1_run(payload, method, lane) for lane in LANES)
    if not (replay_fit / "summary.json").is_file():
        return False
    if (first_fit / "summary.json").read_bytes() != (replay_fit / "summary.json").read_bytes():
        raise ValueError(f"M07 {method} A1 replay summary differs")
    if set(read_document(first_fit / "summary.json")["folds"]) != set(FOLDS):
        raise ValueError(f"M07 {method} A1 summary does not cover the frozen folds")
    folds = {fold: read_document(primary / name) for fold, name in METRICS.items()}
    gains = [row["scores"][method]["update_gain"] for row in folds.values()]
    stats = {view: mean(row["scores"][method][view] for row in folds.values()) for view in VIEWS}
    stats.update(update_gain=mean(gains), fold_sample_sd=stdev(gains), folds_improved=sum(gain > 0 for gain in gains),
                 wins_vs_matched_persistence={view: sum(row["scores"][method][view] < row["scores"]["persistence"][view]
                                                        for row in folds.values()) for view in VIEWS})
    replay_checkpoints = {}
    dataset = adapter()
    for fold, row in folds.items():
        proof = fit_evidence(payload, plan, method, fold, "replay")
        replay_checkpoints[fold] = digest(proof / weight_name(method, fold))
        pointer = root / f"fold-{fold}.json"
        write_json(pointer, {"task": "A4", "fold": int(fold),
                            "a1_fold": str(first_fit / f"fold-{fold}.json")}, freeze=True)
        check_interface(dataset, pointer, row["acquisition"])
    write_json(root / "verification.json", {
        "source": "M07", "task": "A4", "variant": VARIANT, "method": method, "runtime": runtime["cuda"]["device_name"],
        "status": "h100_observation_update_replays_verified", "run_spec_sha256": digest(root / "run-spec.json"),
        "a1_replay_checkpoint_sha256": replay_checkpoints, "matched_fold_sha256": {fold: digest(primary / name)
                                                                               for fold, name in METRICS.items()},
        "original_a4_receipt_sha256": plan["original_a4_receipt_sha256"], "reveal_minutes": plan["reveal_minutes"],
        "scored_windows": sum(row["scored_windows"] for row in folds.values()), "folds": folds, "fold_macro": stats,
    }, freeze=True)
    return True


def advance(payload, root, plan, method, groups, proof, registry):
    device, runtime = runtime_lock(method, "cuda")
    if runtime != read_document(a1_run(payload, method, "primary") / "runtime-lock.json"):
        raise ValueError(f"M07 {method} A4 requires the original H100 runtime")
    write_json(root / "runtime-lock.json", runtime, freeze=True)
    counts = {}
    for lane in LANES:
        directory = root / lane
        directory.mkdir(exist_ok=True)
        for fold, name in METRICS.items():
            path = directory / name
            if path.is_file():
                continue
            run = fit_evidence(payload, plan, method, fold, lane)
            if run is None:
                continue
            row = evaluate(groups, plan["splits"][fold], fold, method, run, proof["folds"][fold], registry, device)
            if lane == "replay" and row != read_document(root / "primary" / name):
                raise ValueError(f"M07 {method} A4 replay disagrees on fold {fold}")
            write_json(path, row, freeze=True)
            print(f"M07 A4 {method} {lane} fold {fold} scored on {runtime['cuda']['device_name']}", flush=True)
        counts[lane] = sum((directory / name).is_file() for name in METRICS.values())
    complete = all(count == len(FOLDS) for count in counts.values()) and verify(payload, root, plan, method, runtime)
    return {**counts, "verified": complete}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--once", action="store_true", help="Score available folds, then exit")
    args = parser.parse_args()
    payload = args.payload.resolve()
    root = payload / "pilot-runs/M07/a4-followup-h100-v1"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        runs = payload / "runs/M07"
        reference = runs / "a4-origin-frame-h100-v1/run-spec.json"
        proof = read_document(runs / "a4-acceptance.json")
        _, groups, _ = M07().load(payload / "data/manifests/M07.json")
        registry = Registry.load()
        plans = {}
        for method in METHODS:
            directory = root / method
            directory.mkdir(exist_ok=True)
            plans[method] = freeze(payload, directory, reference, proof, method, groups)
        results = {}
        while True:
            for method, plan in plans.items():
                if not results.get(method, {}).get("verified"):
                    results[method] = advance(payload, root / method, plan, method, groups, proof, registry)
                updated = datetime.now(timezone.utc).isoformat(timespec="seconds")
                write_json(root / "status.json", {"pid": getpid(), "methods": results, "updated_utc": updated})
            if args.once or all(row["verified"] for row in results.values()):
                break
            sleep(45)


if __name__ == "__main__":
    main()
