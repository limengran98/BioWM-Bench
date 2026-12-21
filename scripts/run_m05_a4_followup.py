"""Apply the accepted M05 reveal protocol to the other seven frozen A1 fits."""

import argparse
import fcntl
from functools import partial
from math import isclose
from pathlib import Path

import numpy as np
import torch

from biowm import a4_missing_methods, m05_a4
from biowm.bergen_benchmark import EPOCHS, SEED, write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_forecast import normalization, score
from biowm.prefix_models import BATCH_SIZE, load_frozen, predict, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import paired
from biowm.s04_a4 import COUNTS, hide_origin
from scripts import run_m05_a4
from scripts.run_acp_h100 import frozen_source_file


METHODS = ("B01", "B02", "B03", "B04", "B05", "B07", "B08")
LANES = run_m05_a4.LANES


def bind_fit(payload, baseline, reference, method):
    run = baseline if method == "B01" else baseline.with_name(f"a1-figure1e-{method}-h100-v1")
    fit = run, run.with_name(f"{run.name}-replay")
    spec, baseline_spec = (read_document(folder / "run-spec.json") for folder in (run, baseline))
    baseline_hash = digest(baseline / "run-spec.json")
    bound = ("source", "task", "variant", "file_sha256", "splits", "history_frames", "horizon_frames",
             "stride_frames", "frame_minutes", "features", "visible_action_channels", "visible_context_keys", "observation_rule")
    if any(spec[key] != baseline_spec[key] for key in bound) or method not in spec["methods"]:
        raise ValueError(f"M05 {method} does not share the frozen A1 protocol")
    if method != "B01" and spec["baseline_protocol_sha256"] != baseline_hash:
        raise ValueError(f"M05 {method} has a different A1 protocol digest")
    for name, expected in spec.get("source_code_sha256", {}).items():
        frozen_source_file(name, expected, payload.parent)
    if method == "B08" and tuple(spec["training"][key] for key in ("seed", "batch_size", "epochs")) != (SEED, BATCH_SIZE, EPOCHS):
        raise ValueError("M05 B08 must use the frozen number of training RNG draws")

    same_files = ["summary.json", "run-spec.json", "runtime-lock.json"]
    weights = {lane: {} for lane in LANES}
    metrics, references = {}, {}
    for fold in baseline_spec["splits"]:
        descriptor, metric = f"fold-{fold}.json", f"fold-{fold}.metrics.json"
        weight = f"{method}.fold-{fold}.pt"
        filename = metric if method == "B01" else f"{method}.{metric}"
        same_files.extend((descriptor, filename))
        if ((run / descriptor).read_bytes() != (baseline / descriptor).read_bytes()
                or not equal_checkpoint(run / weight, fit[1] / weight)):
            raise ValueError(f"M05 {method} checkpoint or split does not match fold {fold}")
        for lane, folder in zip(LANES, fit, strict=True):
            weights[lane][fold] = digest(folder / weight)
        metrics[fold] = digest(run / filename)
        references[fold] = digest(reference / metric)
    if any((run / name).read_bytes() != (fit[1] / name).read_bytes() for name in same_files):
        raise ValueError(f"M05 {method} primary A1 records differ on replay")

    old = read_document(reference / "run-spec.json")
    if old["baseline_protocol_sha256"] != baseline_hash or old["splits"] != baseline_spec["splits"]:
        raise ValueError("The accepted M05 A4 persistence uses a different A1 split")
    code = (Path(__file__), Path(a4_missing_methods.__file__), Path(run_m05_a4.__file__), Path(m05_a4.__file__))
    lock = read_document(run / "runtime-lock.json")
    receipt = baseline.parent / "a4-b06-acceptance.json"
    plan = {"source": "M05", "task": "A4", "variant": m05_a4.VARIANT, "conversion": m05_a4.CONVERSION,
            "methods": [method], "splits": old["splits"], "reveal_minutes": old["reveal_minutes"],
            "baseline_protocol_sha256": baseline_hash, "a1_fit_spec_sha256": digest(run / "run-spec.json"),
            "reference_receipt_sha256": digest(receipt), "reference_fold_sha256": references,
            "checkpoint_sha256": weights, "a1_metrics_sha256": metrics, "a1_fitting_device": lock["device"],
            "scoring_code_sha256": {path.name: digest(path) for path in code},
            "rng_policy": "Share evaluation draws after advancing frozen training draws." if method == "B08" else "Deterministic"}
    return fit, lock, plan


def score_fold(method, fold, fit, train, test, matched, expected, frame, device, registry):
    center, scale = normalization(train)
    weights = torch.load(fit / f"{method}.fold-{fold}.pt", map_location="cpu", weights_only=True)
    if (weights["method"], weights["fold"], weights["feature_center"], weights["feature_scale"]) != (
            method, int(fold), center.tolist(), scale.tolist()):
        raise ValueError(f"M05 {method} checkpoint does not match training normalization in fold {fold}")
    seed = SEED + int(fold)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = registry.initialize_trajectory(method, observations=len(center), actions=0, outputs=len(center)).to(device).eval()
    model.load_state_dict(weights["state_dict"])
    rng = a4_missing_methods.s04_fit_rng(model, train, center, scale, frame, device, seed) if method == "B08" else {}
    forecast = partial(predict, model, device=device)
    measure = partial(score, test, center=center, scale=scale, frame_minutes=frame, method=method)
    numpy_rng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index]):
            hidden = measure(lambda window: forecast(hide_origin(window)))
    finally:
        np.random.set_state(numpy_rng)
    revealed = measure(forecast)
    reference = matched["acquisition_scores"][test.id]
    if matched["acquisition"] != test.id or any(row[key] != reference[key] for row in (expected, hidden, revealed) for key in COUNTS):
        raise ValueError(f"M05 {method} changed the scoring cohort on fold {fold}")
    prior = expected["methods"][method]
    current = revealed["methods"][method]
    tolerance = torch.finfo(torch.float32).eps if method == "B01" else 1e-12
    if any(not isclose(value, prior[key], rel_tol=tolerance, abs_tol=tolerance) for key, value in current.items()):
        raise ValueError(f"M05 {method} did not reproduce its A1 fold {fold}: {current} vs {prior}")
    scores = {method: paired(hidden["methods"][method]["normalized_mae"], current["normalized_mae"]),
              "persistence": matched["scores"]["persistence"]}
    return {"fold": int(fold), "acquisition": test.id, "scored_windows": matched["scored_windows"],
            "hidden_no_previous_observation": matched["hidden_no_previous_observation"],
            "acquisition_scores": {test.id: {**{key: reference[key] for key in COUNTS}, "scores": scores}},
            "scores": scores, "fold_update_gain": {name: row["update_gain"] for name, row in scores.items()},
            "a1_revealed_max_abs_difference": max(abs(value - prior[key]) for key, value in current.items()), **rng}


def run_method(payload, baseline, groups, frame, registry, method):
    runs = baseline.parent
    reference = runs / "a4-origin-frame-persistence-h100-v1"
    reference_replay = reference.with_name(f"{reference.name}-replay")
    fits, locked, plan = bind_fit(payload, baseline, reference, method)
    device, runtime = runtime_lock(method, "cuda")
    if (method == "B01" and (locked["device"] != "cpu" or runtime["packages"] != locked["packages"] or
                             runtime["python"] != locked["python"])) or (method != "B01" and runtime != locked):
        raise ValueError(f"M05 {method} requires the frozen runtime")
    candidate = payload / "pilot-runs/M05/a4-frozen-methods-h100-v1" / method
    candidate.mkdir(parents=True, exist_ok=True)
    accepted = read_document(runs / "a4-b06-acceptance.json")
    if accepted["status"] != "h100_observation_update_replays_verified":
        raise ValueError("M05 requires the accepted same-origin persistence")
    with (candidate / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(candidate / "run-spec.json", plan, freeze=True)
        for lane, fit in zip(LANES, fits, strict=True):
            output = candidate / lane
            output.mkdir(exist_ok=True)
            write_json(output / "runtime-lock.json", runtime, freeze=True)
            totals = {}
            for fold, split in plan["splits"].items():
                name = f"fold-{fold}.metrics.json"
                matched = read_document(reference / name)
                metric = fit / (name if method == "B01" else f"{method}.{name}")
                if (digest(reference / name) != plan["reference_fold_sha256"][fold] or
                        (reference / name).read_bytes() != (reference_replay / name).read_bytes() or
                        matched != accepted["folds"][fold] or digest(metric) != plan["a1_metrics_sha256"][fold] or
                        digest(fit / f"{method}.fold-{fold}.pt") != plan["checkpoint_sha256"][lane][fold]):
                    raise ValueError(f"M05 {method} input evidence changed on fold {fold}")
                test, = (group for group in groups if split[group.id] == "test")
                result = output / name
                if not result.exists():
                    train = [group for group in groups if split[group.id] == "train"]
                    expected = read_document(metric)["acquisition_scores"][test.id]
                    row = score_fold(method, fold, fit, train, test, matched, expected, frame, device, registry)
                    write_json(result, row, freeze=True)
                totals[fold] = read_document(result)["fold_update_gain"]
                print(f"M05 A4 {method} {lane} fold {fold} on {runtime['cuda']['device_name']}", flush=True)
            write_json(output / "summary.json", {"source": "M05", "task": "A4", "variant": m05_a4.VARIANT,
                       "methods": [method], "folds": totals}, freeze=True)
        a4_missing_methods.publish(payload, candidate, runs, baseline, fits, plan, "M05", method, "a4-origin-frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", required=True, choices=METHODS)
    args = parser.parse_args()
    payload = args.payload.resolve()
    baseline = payload / "runs/M05/a1-figure1e-v1"
    registry = Registry.load()
    _, groups, _, frame = load_frozen(registry, baseline, payload / "data/manifests/M05.json")
    for method in dict.fromkeys(args.methods):
        run_method(payload, baseline, groups, frame, registry, method)


if __name__ == "__main__":
    main()
