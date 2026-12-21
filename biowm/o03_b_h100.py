"""Run GPU population reference methods on the frozen O03 unseen-guide task."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .metrics import budget_auc
from .o02_benchmark import file_sha256
from .o03_perturbation import BUDGETS, SOURCE, VARIANT, checked_array, checked_fold
from .prefix_models import runtime_lock


METHODS = ("training_mean", "matched_control")


def energy(truth, predicted):
    if (truth.shape != predicted.shape or not truth.isfinite().all() or not predicted.isfinite().all()):
        raise ValueError("O03 population shapes or measurements differ from the frozen score")

    def distance(left, right):
        return torch.cdist(left, right, compute_mode="donot_use_mm_for_euclid_dist").mean()

    return float((2 * distance(truth, predicted) - distance(truth, truth) - distance(predicted, predicted)).clamp_min(0))


def score(inputs, fold, spec, device):
    def gpu(values):
        return torch.as_tensor(values, device=device, dtype=torch.float64)

    arrays = {name: checked_array(inputs, spec, fold, name) for name in spec["matrices"]}
    initial = gpu(arrays["fit"]["training_mean"])
    support = arrays["support-1-inputs"]
    support_truth = gpu(arrays["support-1-truth"]["expression"])
    support_controls = gpu(support["controls"])
    query = arrays["query-inputs"]
    query_truth = gpu(arrays["query-truth"]["expression"])
    query_controls = gpu(query["controls"])
    targets = spec["heldout_targets"]
    if any(set(array["targets"]) != set(targets) for array in (support, query)):
        raise ValueError("O03 support and query must contain every held-out target")
    by_method = {method: {budget: {} for budget in BUDGETS} for method in METHODS}
    for target in targets:
        s = torch.as_tensor(np.flatnonzero(support["targets"] == target), device=device)
        q = torch.as_tensor(np.flatnonzero(query["targets"] == target), device=device)
        train_mean = initial.expand(len(q), -1)
        measured_support, measured_query = support_truth[s], query_truth[q]
        for method, base, support_prediction in (("training_mean", train_mean, initial),
                                                  ("matched_control", query_controls[q], support_controls[s])):
            offset = (measured_support - support_prediction).mean(dim=0)
            by_method[method][0][target] = energy(measured_query, base)
            by_method[method][1][target] = energy(measured_query, base + offset)
    scores = {}
    for method, budgets in by_method.items():
        curve = [{"budget": budget, "query_macro_energy": mean(budgets[budget].values()), "by_target": budgets[budget]}
                 for budget in BUDGETS]
        auc = budget_auc([(row["budget"], row["query_macro_energy"]) for row in curve], max_budget=BUDGETS[-1])
        scores[method] = {"budget_auc": auc, "points": curve}
    return scores


def run(inputs, output):
    device, lock = runtime_lock("B03", "cuda")
    spec_path = inputs / "run-spec.json"
    spec = read_document(spec_path)
    if (spec["source"], spec["task"], spec["variant"], tuple(spec["budgets"])) != (SOURCE, "B", VARIANT, BUDGETS):
        raise ValueError("Expected the frozen O03 unseen-guide task")
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"source": SOURCE, "task": "B", "variant": VARIANT, "reference_methods": METHODS,
               "benchmark_spec_sha256": file_sha256(spec_path), "budgets": BUDGETS,
               "update": "Mean residual within each target in the revealed support library.",
               "metric": "Empirical energy V statistic, with equal target weight within each query fold."}, freeze=True)
    folds = {}
    for key in sorted(spec["folds"], key=int):
        _, _, metadata, fold = checked_fold(inputs / f"fold-{key}.json")
        if str(fold) != key:
            raise ValueError("O03 fold reference and data differ")
        scores = score(inputs, fold, metadata, device)
        folds[key] = {method: scores[method]["budget_auc"] for method in METHODS}
        write_json(output / f"fold-{key}.metrics.json", {"fold": fold, "libraries": metadata["libraries"], "scores": scores})
        print(f"O03 B H100 fold {fold} budget AUC {folds[key]}", flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "B", "variant": VARIANT, "folds": folds,
               "macro_budget_auc": {method: mean(row[method] for row in folds.values()) for method in METHODS}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
