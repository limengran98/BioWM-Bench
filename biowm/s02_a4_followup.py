"""Score additional replayed S02 models on the existing five-frame reveal."""

import argparse
import fcntl
from importlib import metadata
from pathlib import Path
from statistics import mean, stdev

from . import s02_observation_update as a4
from .bergen_benchmark import write_json
from .evidence import read_document
from .prefix_models import runtime_lock
from .registry import Registry
from .s02_benchmark import digest
from .s02_models import load_frozen


METHODS = ("B02", "B04", "B06")


def reference(payload, batch, baseline, folds):
    runs = payload / "runs/S02"
    accepted = runs / "a4-acceptance.json"
    proof = read_document(accepted)
    existing = runs / "a4-observation-update-B03-h100-v1"
    config = existing / "run-spec.json"
    spec = read_document(config)
    baseline_sha = digest(baseline / "run-spec.json")
    if (proof["status"] != "h100_observation_update_replays_verified"
            or proof["methods"]["B03"]["run_spec_sha256"] != digest(config)
            or proof["baseline_protocol_sha256"] != baseline_sha or spec["splits"] != folds
            or any(digest(Path(__file__).with_name(name)) != value
                   for name, value in spec["source_code_sha256"].items())):
        raise ValueError("S02 A4 follow-up must use the accepted reference protocol")
    files = {fold: existing / f"fold-{fold}.metrics.json" for fold in folds}
    metrics = {fold: read_document(file) for fold, file in files.items()}
    for fold, row in metrics.items():
        expected = proof["methods"]["B03"]["folds"][fold]
        if any(row[key] != expected[key] for key in ("scores", "scored_windows", "observed_update_windows")):
            raise ValueError(f"S02 A4 reference audit differs on fold {fold}")
    write_json(batch / "reference-lock.json", {"acceptance_sha256": digest(accepted),
               "baseline_protocol_sha256": baseline_sha, "a4_run_spec_sha256": digest(config),
               "reference_metric_sha256": {fold: digest(file) for fold, file in files.items()},
               "followup_code_sha256": digest(Path(__file__))}, freeze=True)
    return metrics


def check_comparator(row, reference, method, fold):
    if (row["scored_windows"] != reference["scored_windows"]
            or row["observed_update_windows"] != reference["observed_update_windows"]
            or row["scores"]["persistence"] != reference["scores"]["persistence"]
            or row["fields"].keys() != reference["fields"].keys()):
        raise ValueError(f"S02 A4 {method} changed the reference cohort or scores on fold {fold}")
    keys = ("scored_windows", "observed_update_windows", "scored_timepoints", "valid_cells")
    for field, values in row["fields"].items():
        expected = reference["fields"][field]
        if (values["scores"]["persistence"] != expected["scores"]["persistence"]
                or any(values[key] != expected[key] for key in keys)):
            raise ValueError(f"S02 A4 {method} changed the matched persistence on field {field}")


def run_method(payload, batch, original, fields, matched, registry, method):
    root = batch / method
    root.mkdir(exist_ok=True)
    baseline, fitted, replay = a4.paths(payload, method)
    fit_spec = read_document(fitted / "run-spec.json")
    if any(digest(Path(__file__).with_name(name)) != value for name, value in fit_spec["source_code_sha256"].items()):
        raise ValueError(f"S02 A1 {method} source differs from the audited fit")
    a4.freeze(root, method, original, baseline, fitted, replay)
    device, lock = runtime_lock(method, "cuda")
    lock["packages"]["pandas"] = metadata.version("pandas")
    if lock != read_document(fitted / "runtime-lock.json"):
        raise ValueError(f"S02 A4 requires the independently replayed {method} H100 runtime")
    for lane, fit in zip(a4.LANES, (fitted, replay), strict=True):
        output = root / lane
        output.mkdir(exist_ok=True)
        write_json(output / "runtime-lock.json", lock, freeze=True)
        folds = {}
        for fold in original["splits"]:
            result = output / f"fold-{fold}.metrics.json"
            measured = (read_document(result) if result.is_file()
                        else a4.score_fold(baseline, fit, original, fields, method, fold, device, registry))
            check_comparator(measured, matched[fold], method, fold)
            write_json(result, measured, freeze=True)
            folds[fold] = measured["fold_update_gain"]
            print(f"S02 A4 {method} {lane} fold {fold} H100 gain {folds[fold][method]:.8f}", flush=True)
        write_json(output / "summary.json", {"source": "S02", "task": "A4", "variant": a4.VARIANT,
                   "methods": [method], "folds": folds}, freeze=True)
    _, metrics = a4.verified_method(root, method)
    scores = [row["scores"] for row in metrics.values()]
    gains = [row["model"]["update_gain"] for row in scores]
    macro = {key: mean(row["model"][key] for row in scores) for key in ("frozen", "updated", "update_gain")}
    macro.update(fold_sample_sd=stdev(gains), folds_improved=sum(gain > 0 for gain in gains),
                 wins_vs_persistence={key: sum(row["model"][key] < row["persistence"][key] for row in scores)
                                      for key in ("frozen", "updated")})
    report = {"source": "S02", "task": "A4", "variant": a4.VARIANT, "method": method,
              "status": "h100_observation_update_replays_verified", "fold_macro": macro,
              "reference_lock_sha256": digest(batch / "reference-lock.json"),
              "run_spec_sha256": digest(root / "run-spec.json"),
              "folds": {fold: {key: row[key] for key in ("scores", "scored_windows", "observed_update_windows")}
                        for fold, row in metrics.items()}}
    write_json(root / "verification.json", report, freeze=True)
    print(f"S02 A4 {method} verified on five independently replayed H100 folds", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    batch = payload / "pilot-runs/S02/a4-followup-h100-v1"
    batch.mkdir(parents=True, exist_ok=True)
    with (batch / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline, _, _ = a4.paths(payload, METHODS[0])
        print("S02 A4 follow-up: verifying the original recordings and replicate splits", flush=True)
        original, fields = load_frozen(baseline, payload / "data/manifests/S02.json", 4)
        matched = reference(payload, batch, baseline, original["splits"])
        registry = Registry.load()
        evidence = {method: run_method(payload, batch, original, fields, matched, registry, method)
                    for method in METHODS}
        write_json(batch / "verification.json", {"source": "S02", "task": "A4", "variant": a4.VARIANT,
                   "status": "h100_observation_update_replays_verified", "methods": evidence}, freeze=True)


if __name__ == "__main__":
    main()
