"""Re-score each completed S09 A3 fixed-step primary checkpoint on H100."""

import argparse
from math import isclose
from pathlib import Path
import re
from statistics import mean, stdev

import torch

from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.prefix_models import runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s09_a3_fixed_h100 import FOLDS, METHOD, paths
from biowm.s09_a3_knot_cde import KnotCDEEndpoint
from biowm.s09_paired_models import load_frozen_pairs, prepare_fold, score_endpoints


COMPARATORS = ("training_median", "last_frame_ridge", "prefix_ridge", "B03", "B05")
TRAINING_FINISHED = re.compile(
    r"^S09 B07 fold (\d+) training finished: ([\d,]+) optimizer updates, "
    r"([\d,]+) planned batches, (\d+) training seconds$", re.MULTILINE
)


def training_cost(path, primary_name, *, replay=False):
    primary, _, repeated = path.read_text().partition(f"Starting S09 A3 fixed-grid B07 {primary_name}-replay")
    log = repeated if replay else primary
    lane = "replay" if replay else "primary"
    costs = {}
    for fold, updates, batches, seconds in TRAINING_FINISHED.findall(log):
        count, elapsed = int(updates.replace(",", "")), int(seconds)
        previous = costs.get(fold)
        if updates != batches or (previous and (
                previous["optimizer_updates"] != count or previous["training_seconds"] > elapsed)):
            raise ValueError(f"Ambiguous or incomplete {lane} training count for fold {fold}")
        costs[fold] = {"optimizer_updates": count, "training_seconds": elapsed}
    if set(costs) != set(FOLDS):
        raise ValueError(f"Expected completed {lane} training logs on each frozen fold")
    return costs


def close(left, right):
    return isclose(left, right, abs_tol=1e-11, rel_tol=1e-10)


def review(store, *, paired_data=None):
    pilot, primary, _ = paths(store)
    device, runtime = runtime_lock(METHOD, "cuda")
    baseline, source, groups = paired_data if paired_data is not None else load_frozen_pairs(store)
    spec_file = primary / "run-spec.json"
    spec = read_document(spec_file)
    summary = read_document(primary / "summary.json")
    if (runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]
            or runtime != read_document(primary / "runtime-lock.json")
            or (summary["source"], summary["task"], summary["variant"], summary["methods"], set(summary["folds"])) !=
            ("S09", "A3", source["variant"], [METHOD], set(FOLDS))
            or any(spec[key] != value for key, value in source.items() if key != "methods")
            or spec["baseline_protocol_sha256"] != digest(baseline / "run-spec.json")):
        raise ValueError("S09 A3 fixed-step primary differs from the actual H100 or frozen paired protocol")

    models = {}
    for method in ("B03", "B05"):
        receipt = read_document(pilot / f"A3.{method}-h100-verification.json")
        if (receipt["status"], receipt["methods"], set(receipt["folds"])) != ("h100_replay_verified", [method], set(FOLDS)):
            raise ValueError(f"S09 A3 comparator {method} requires verified independent replay")
        models[method] = receipt

    labels = [column[0] for column in source["marker_columns"]]
    solver = spec["solver"]
    costs = training_cost(pilot / "cci-a3-b07-fixed-h100.log", primary.name)
    registry = Registry.load()
    folds = {}
    for fold in FOLDS:
        roles = source["splits"][fold]
        training = [groups[name] for name, role in roles.items() if role == "train"]
        held_out, = (groups[name] for name, role in roles.items() if role == "test")
        _, _, query, truth, normalization = prepare_fold(training, held_out, device)
        weights = primary / f"{METHOD}.fold-{fold}.pt"
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        if (checkpoint["method"], checkpoint["fold"], checkpoint["normalization"], checkpoint["solver"]) != (
                METHOD, int(fold), normalization, solver
        ) or any(not tensor.isfinite().all() for tensor in checkpoint["state_dict"].values()):
            raise ValueError(f"S09 A3 fixed-step checkpoint differs from the fitted protocol on fold {fold}")
        model = KnotCDEEndpoint(registry, len(labels), substeps=solver["substeps_per_observation_interval"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        scores = score_endpoints(model.eval(), query, truth, held_out.wells)
        metrics_path = primary / f"fold-{fold}.metrics.json"
        metrics = read_document(metrics_path)
        reference = read_document(baseline / metrics_path.name)
        counts = dict(zip(labels, torch.isfinite(truth).sum(dim=0).tolist(), strict=True))
        if (metrics["held_out"] != held_out.id or reference["held_out"] != held_out.id
                or counts != metrics["scored_pairs"] or counts != {
                    label: reference["markers"][label]["test_pairs"] for label in labels}
                or metrics["fold_nmae"] != summary["folds"][fold]
                or not close(mean(scores), metrics["fold_nmae"][METHOD])
                or not all(close(score, metrics["readout_nmae"][label])
                           for label, score in zip(labels, scores, strict=True))):
            raise ValueError(f"S09 A3 fixed-step held-out scores or paired members differ on fold {fold}")
        errors = {key: reference["normalized_mae"][key] for key in COMPARATORS[:3]}
        for method, receipt in models.items():
            row = read_document(pilot / receipt["primary"] / metrics_path.name)
            if row["held_out"] != held_out.id or row["scored_pairs"] != counts or row["fold_nmae"] != receipt["folds"][fold]:
                raise ValueError(f"S09 A3 comparator {method} uses different evidence on fold {fold}")
            errors[method] = row["fold_nmae"][method]
        folds[fold] = {"held_out": held_out.id, "readouts": len(labels), "scored_cell_readout_pairs": sum(counts.values()),
                       "nmae": {**errors, METHOD: metrics["fold_nmae"][METHOD]}, **costs[fold],
                       "max_rescore_readout_delta": max(abs(score - metrics["readout_nmae"][label])
                                                        for label, score in zip(labels, scores, strict=True)),
                       "metrics_sha256": digest(metrics_path), "checkpoint_sha256": digest(weights)}
        print(f"S09 A3 fixed-step B07 fold {fold} re-scored on H100", flush=True)

    def macro(name):
        values = [row["nmae"][name] for row in folds.values()]
        return {"mean": mean(values), "sample_sd": stdev(values)}

    comparisons = {}
    for name in COMPARATORS:
        improvements = [row["nmae"][name] - row["nmae"][METHOD] for row in folds.values()]
        comparisons[name] = {"mean_paired_improvement": mean(improvements), "sample_sd": stdev(improvements),
                             "wins": sum(value > 0 for value in improvements)}
    return {"source": "S09", "task": "A3", "method": METHOD, "variant": source["variant"],
            "status": "primary_h100_checkpoint_rescored_independent_replay_pending",
            "device": runtime["cuda"]["device_name"], "solver": solver, "folds": folds,
            "fold_macro_nmae": {name: macro(name) for name in (*COMPARATORS, METHOD)},
            "comparisons": comparisons, "training_seconds": sum(row["training_seconds"] for row in folds.values()),
            "optimizer_updates": sum(row["optimizer_updates"] for row in folds.values()),
            "run_spec_sha256": digest(spec_file), "baseline_protocol_sha256": spec["baseline_protocol_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    store = args.store.resolve()
    pilot, _, _ = paths(store)
    write_json(pilot / "A3.B07-fixed-primary-review.json", review(store), freeze=True)


if __name__ == "__main__":
    main()
