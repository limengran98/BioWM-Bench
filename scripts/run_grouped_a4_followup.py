"""Replay additional S06 and S07 A1 methods with the accepted A4 references."""

import argparse
import fcntl
from functools import partial
from importlib import metadata
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from biowm import a4_missing_methods, s06_a4_adapter, s07_a4_adapter
from biowm.bergen_benchmark import EPOCHS, SEED, write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_forecast import normalization, score
from biowm.prefix_models import BATCH_SIZE, load_frozen, predict, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import paired
from biowm.s04_a4 import COUNTS, hide_origin


SOURCES = {"S06": ("a1-figure3", s06_a4_adapter), "S07": ("a1-measured-prefix", s07_a4_adapter)}
METHODS = ("B01", "B02", "B03", "B04", "B05", "B07", "B08")
LANES = a4_missing_methods.LANES


def metric_name(method, fold):
    return f"{'' if method == 'B01' else method + '.'}fold-{fold}.metrics.json"


def bind(source, method, baseline, reference):
    runs = baseline.parent
    prefix, adapter = SOURCES[source]
    version = 2 if (source, method) == ("S06", "B04") else 1
    primary = baseline if method == "B01" else runs / f"{prefix}-{method}-h100-v{version}"
    fits = primary, primary.with_name(f"{primary.name}-replay")
    fit, original, comparator = (read_document(path / "run-spec.json") for path in (primary, baseline, reference))
    previous = runs / "a4-b06-acceptance.json"
    receipt = read_document(previous)
    frozen_keys = ("source", "task", "variant", "file_sha256", "splits", "features", "frame_minutes",
                   "history_frames", "horizon_frames", "stride_frames", "visible_action_channels", "visible_context_keys")
    baseline_hash = digest(baseline / "run-spec.json")
    if (any(fit[key] != original[key] for key in frozen_keys) or method not in fit["methods"]
            or (method != "B01" and fit["baseline_protocol_sha256"] != baseline_hash)
            or (receipt["source"], receipt["task"], receipt["variant"], receipt["status"]) != (
                source, "A4", adapter.VARIANT, "h100_observation_update_replays_verified")
            or comparator["baseline_protocol_sha256"] != baseline_hash
            or comparator["splits"] != original["splits"] or comparator["reveal_minutes"] != original["frame_minutes"]):
        raise ValueError(f"{source} {method} does not share the accepted A1 and A4 protocol")
    if method == "B08" and tuple(fit["training"][k] for k in ("seed", "batch_size", "epochs")) != (SEED, BATCH_SIZE, EPOCHS):
        raise ValueError(f"{source} B08 has a different training random stream")
    same = ["run-spec.json", "runtime-lock.json", "summary.json"]
    weights = {lane: {} for lane in LANES}
    references, scores = {}, {}
    for fold in original["splits"]:
        descriptor = f"fold-{fold}.json"
        metric = metric_name(method, fold)
        weight = f"{method}.fold-{fold}.pt"
        same.extend((descriptor, metric))
        if ((primary / descriptor).read_bytes() != (baseline / descriptor).read_bytes()
                or not equal_checkpoint(primary / weight, fits[1] / weight)):
            raise ValueError(f"{source} {method} A1 differs on fold {fold}")
        for lane, run in zip(LANES, fits, strict=True):
            weights[lane][fold] = digest(run / weight)
        references[fold] = digest(reference / f"fold-{fold}.metrics.json")
        scores[fold] = digest(primary / metric)
    if any((primary / name).read_bytes() != (fits[1] / name).read_bytes() for name in same):
        raise ValueError(f"{source} {method} A1 replay records differ")
    lock = read_document(primary / "runtime-lock.json")
    adapter_path = Path(adapter.__file__)
    modules = ("prefix_forecast.py", "prefix_models.py", "trajectory_models.py", "grouped_prefix.py",
               "bergen_benchmark.py", "s04_a4.py", "m07_b08_a4.py", "s02_observation_update.py",
               f"{source.lower()}_benchmark.py")
    code = (Path(__file__), Path(a4_missing_methods.__file__), adapter_path, *(adapter_path.with_name(n) for n in modules))
    plan = {"source": source, "task": "A4", "variant": adapter.VARIANT, "conversion": adapter.CONVERSION,
            "methods": [method], "splits": original["splits"], "reveal_minutes": original["frame_minutes"],
            "a1_fitting_device": lock["device"], "baseline_protocol_sha256": baseline_hash,
            "a1_fit_spec_sha256": digest(primary / "run-spec.json"), "a1_source_code_sha256": fit.get("source_code_sha256", {}),
            "a1_metrics_sha256": scores, "checkpoint_sha256": weights, "reference_receipt_sha256": digest(previous),
            "reference_fold_sha256": references, "scoring_code_sha256": {path.name: digest(path) for path in code},
            "rng_policy": "Advance frozen training draws and use common evaluation draws." if method == "B08" else "Deterministic"}
    return fits, lock, plan, receipt


def score_fold(source, method, fold, fit, train, test, reference, expected, frame, device, registry):
    center, scale = normalization(train)
    checkpoint = torch.load(fit / f"{method}.fold-{fold}.pt", map_location="cpu", weights_only=True)
    expected_groups, reference_groups = expected["acquisition_scores"], reference["acquisition_scores"]
    if ((checkpoint["method"], checkpoint["fold"], checkpoint["feature_center"], checkpoint["feature_scale"])
            != (method, int(fold), center.tolist(), scale.tolist())
            or set(reference_groups) != set(expected_groups) or set(reference_groups) != {group.id for group in test}):
        raise ValueError(f"{source} {method} checkpoint or acquisition membership changed on fold {fold}")
    seed = SEED + int(fold)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = registry.initialize_trajectory(method, observations=len(center), actions=0, outputs=len(center)).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    rng = a4_missing_methods.s04_fit_rng(model, train, center, scale, frame, device, seed) if method == "B08" else {}
    forecast = partial(predict, model, device=device)
    tolerance = torch.finfo(torch.float32).eps if method == "B01" else 1e-12
    rows, differences = {}, []
    for group in test:
        comparator = reference_groups[group.id]
        original = expected_groups[group.id]
        measure = partial(score, group, center=center, scale=scale, frame_minutes=frame, method="model")
        numpy_rng = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[device.index]):
                hidden = measure(lambda window: forecast(hide_origin(window)))
        finally:
            np.random.set_state(numpy_rng)
        revealed = measure(forecast)
        if any(row[key] != comparator[key] for row in (original, hidden, revealed) for key in COUNTS):
            raise ValueError(f"{source} {method} changed the A1 scoring cohort for acquisition {group.id}")
        measured, frozen = revealed["methods"]["model"], original["methods"][method]
        if any(not isclose(value, frozen[key], rel_tol=tolerance, abs_tol=tolerance) for key, value in measured.items()):
            raise ValueError(f"{source} {method} changed the revealed A1 scores on {group.id}: {measured} vs {frozen}")
        differences.extend(abs(value - frozen[key]) for key, value in measured.items())
        values = paired(hidden["methods"]["model"]["normalized_mae"], measured["normalized_mae"])
        rows[group.id] = {**{k: comparator[k] for k in COUNTS},
                          "scores": {method: values, "persistence": comparator["scores"]["persistence"]}}
    model_scores = paired(*(mean(row["scores"][method][view] for row in rows.values()) for view in ("frozen", "updated")))
    scores = {method: model_scores, "persistence": reference["scores"]["persistence"]}
    return {**reference, "scores": scores, "acquisition_scores": rows,
            "fold_update_gain": {label: values["update_gain"] for label, values in scores.items()},
            "a1_revealed_max_abs_difference": max(differences), **rng}


def run(payload, source, method):
    runs = payload / "runs" / source
    prefix, _ = SOURCES[source]
    baseline = runs / f"{prefix}-v1"
    reference = runs / "a4-origin-frame-persistence-h100-v1"
    reference_replay = reference.with_name(f"{reference.name}-replay")
    fits, expected_lock, plan, accepted = bind(source, method, baseline, reference)
    registry = Registry.load()
    _, groups, _, frame = load_frozen(registry, baseline, payload / "data" / "manifests" / f"{source}.json")
    device, lock = runtime_lock(method, "cuda")
    lock["packages"].update({name: metadata.version(name) for name in expected_lock["packages"].keys() - lock["packages"].keys()})
    if (method == "B01" and (expected_lock["device"] != "cpu" or
            any(lock[key] != expected_lock[key] for key in ("python", "packages", "torch_threads")))) or (
            method != "B01" and lock != expected_lock):
        raise ValueError(f"{source} {method} requires the pinned A1 runtime")
    candidate = payload / "pilot-runs" / source / "a4-frozen-methods-h100-v1" / method
    candidate.mkdir(parents=True, exist_ok=True)
    with (candidate / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(candidate / "run-spec.json", plan, freeze=True)
        for lane, fit in zip(LANES, fits, strict=True):
            output = candidate / lane
            output.mkdir(exist_ok=True)
            write_json(output / "runtime-lock.json", lock, freeze=True)
            totals = {}
            for fold, assignment in plan["splits"].items():
                name = f"fold-{fold}.metrics.json"
                ref = read_document(reference / name)
                metric = fit / metric_name(method, fold)
                if (digest(reference / name) != plan["reference_fold_sha256"][fold]
                        or (reference / name).read_bytes() != (reference_replay / name).read_bytes()
                        or ref != accepted["folds"][fold] or digest(metric) != plan["a1_metrics_sha256"][fold]
                        or digest(fit / f"{method}.fold-{fold}.pt") != plan["checkpoint_sha256"][lane][fold]):
                    raise ValueError(f"{source} {method} frozen evidence changed on fold {fold}")
                result = output / name
                if not result.is_file():
                    print(f"{source} A4 {method} {lane} fold {fold} scoring on {lock['cuda']['device_name']}", flush=True)
                    train = [group for group in groups if assignment[group.id] == "train"]
                    test = [group for group in groups if assignment[group.id] == "test"]
                    row = score_fold(source, method, fold, fit, train, test, ref, read_document(metric), frame, device, registry)
                    write_json(result, row, freeze=True)
                totals[fold] = read_document(result)["fold_update_gain"]
                print(f"{source} A4 {method} {lane} fold {fold} scored", flush=True)
            write_json(output / "summary.json", {"source": source, "task": "A4", "variant": plan["variant"],
                       "methods": [method], "folds": totals}, freeze=True)
        a4_missing_methods.publish(payload, candidate, runs, baseline, fits, plan, source, method, "a4-origin-frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--method", required=True, choices=METHODS)
    args = parser.parse_args()
    run(args.payload.resolve(), args.source, args.method)


if __name__ == "__main__":
    main()
