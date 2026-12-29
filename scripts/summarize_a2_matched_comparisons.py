"""Summarize the six verified A2 sources with matched observed forecast origins."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

from scripts.compare_verified_persistence import comparison_rows, folds, replayed_runs
from scripts.verify_forecast_information import A2_FOLDS, A2_METHODS, O04_O06_FOLDS, O04_O06_METHODS, a2_rows


SOURCES = ("M04", "O01", "O02", "O03", "O04", "O06")
PILOTS = (
    ("forecast-information-v1/A2", A2_FOLDS, A2_METHODS),
    ("a2-o04-o06-matched-origins-v1", O04_O06_FOLDS, O04_O06_METHODS),
)


def load(path):
    return json.loads(path.read_bytes())


def original_folds(runs, index):
    records = {}
    for row, evidence in replayed_runs(index / "data-task-method.csv"):
        if row["task"] != "A2":
            continue
        keys = (row["source_id"], row["method_id"], evidence["run"])
        spec = load(runs / evidence["frozen_protocol"])
        for fold, (_, metric) in folds(runs, evidence, "A2", row["method_id"]).items():
            records[(*keys, fold)] = spec, metric
    return records


def rescored_folds(pilots):
    records = {}
    for directory, sources, methods in PILOTS:
        run = pilots / directory
        for method in methods:
            runtime = load(run / method / "primary/runtime-lock.json")
            if runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]:
                raise ValueError(f"Expected matched-origin H100 evidence in {run / method}")
        for row in a2_rows(run, sources, methods):
            if row["anchor"] != "latest":
                continue
            key = row["source_id"], row["method"], str(row["target_minute"])
            if key in records:
                raise ValueError(f"Multiple latest-origin scores for {key}")
            records[key] = row, run / row["method"]
    return records


def matched_origin(source, fold, spec, metric):
    if source == "M04" and spec["input"].startswith("only the first measured frame;"):
        return "first_measured_frame_per_well", None
    if source == "O03" and spec["origin_hour"] == 6:
        return "query_replicate_6h_population", 360
    if source in ("O04", "O06"):
        latest = max(spec["folds"][fold]["train_minutes"])
        if metric["initial_minute"] == latest:
            return "latest_visible_snapshot", latest
    raise ValueError(f"Unverified matched origin for {source} fold {fold}")


def paired_folds(payload, index):
    runs = payload / "runs"
    original = original_folds(runs, index)
    rescored = rescored_folds(payload / "pilot-runs")
    seen = set()
    for task, source, method, fold, _, model, persistence, run, replay, reference in comparison_rows(runs, index):
        if task != "A2":
            continue
        key = source, method, fold
        if key in seen:
            raise ValueError(f"Duplicate A2 model-fold {key}")
        seen.add(key)
        spec, metric = original[source, method, run, fold]
        evidence = {"run": run, "replay": replay, "reference_run": reference}
        if key in rescored:
            row, directory = rescored.pop(key)
            method_spec = load(directory / "primary/run-spec.json")
            folded = load(directory / "primary" / f"{source}.fold-{fold}.metrics.json")
            source_spec = runs / Path(run).parent / "run-spec.json"
            latest = max(spec["folds"][fold]["train_minutes"])
            if (method_spec["protocol_hashes"][source] != sha256(source_spec.read_bytes()).hexdigest()
                    or (metric["target_minute"], metric["scored_cells"], latest) !=
                    (row["target_minute"], folded["scored_cells"], row["anchor_minute"])):
                raise ValueError(f"Matched-origin rescore differs from the accepted cohort in {key}")
            model, persistence = row["model_energy_distance"], row["persistence_energy_distance"]
            origin, minute = "latest_visible_snapshot", latest
            evidence.update({"rescoring_run": str(directory.relative_to(payload)), "resampling_draws": row["draws"]})
        else:
            origin, minute = matched_origin(source, fold, spec, metric)
        if any(not isfinite(value) or value < 0 for value in (model, persistence)):
            raise ValueError(f"Invalid A2 distance in {key}")
        yield {"source": source, "method": method, "fold": fold, "forecast_origin": origin,
               "forecast_origin_minute": minute, "model_energy_distance": model,
               "persistence_energy_distance": persistence, "evidence": evidence}
    if rescored:
        raise ValueError("Matched-origin rescoring includes an unmatched A2 target")


def summarize(payload, index):
    methods = defaultdict(list)
    for row in paired_folds(payload, index):
        methods[row["source"], row["method"]].append(row)
    if set(methods) != {(source, method) for source in SOURCES for method in A2_METHODS}:
        raise ValueError("Expected four verified A2 methods across all six sources")
    results = {source: {"methods": {}} for source in SOURCES}
    for (source, method), rows in sorted(methods.items()):
        if len(rows) != 2:
            raise ValueError(f"Expected two distinct A2 holdouts for {source} {method}")
        model = mean(row["model_energy_distance"] for row in rows)
        persistence = mean(row["persistence_energy_distance"] for row in rows)
        delta = [row["persistence_energy_distance"] - row["model_energy_distance"] for row in rows]
        results[source]["methods"][method] = {
            "model_fold_mean": model, "persistence_fold_mean": persistence, "model_to_persistence_ratio": model / persistence,
            "mean_paired_improvement": mean(delta), "paired_improvement_fold_sample_sd": stdev(delta),
            "folds_with_lower_model_error": sum(change > 0 for change in delta), "folds": rows,
        }
    for description in results.values():
        values = description["methods"].values()
        description["median_method_to_persistence_ratio"] = median(item["model_to_persistence_ratio"] for item in values)
    paired = [method for source in results.values() for method in source["methods"].values()]
    return {"task": "A2", "sources": results, "source_method_comparisons": len(paired),
            "source_methods_with_lower_fold_mean": sum(row["mean_paired_improvement"] > 0 for row in paired),
            "fold_comparisons": sum(len(row["folds"]) for row in paired),
            "folds_with_lower_model_error": sum(row["folds_with_lower_model_error"] for row in paired),
            "median_of_six_source_medians": median(row["median_method_to_persistence_ratio"] for row in results.values()),
            "scope": "Paired observed-origin comparisons. M04 and O03 use their protocol's sole visible origin. "
                     "The other sources use the latest snapshot. Matched-origin rescoring reuses accepted model weights. "
                     "Sampling draws are averaged within each holdout."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path("docs/benchmark-index"))
    args = parser.parse_args()
    print(json.dumps(summarize(args.payload, args.index), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
