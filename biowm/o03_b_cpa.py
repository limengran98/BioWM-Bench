"""Fit CPA on O03 B and transfer predictions using the fixed public GO graph."""

import argparse
import fcntl
from importlib import metadata
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .metrics import budget_auc
from .o02_benchmark import SEED, file_sha256
from .o03_b_h100 import energy
from .o03_b_state import GO_SHA256, read_graph, unseen_codes
from .o03_perturbation import BUDGETS, SOURCE, VARIANT, checked_array, checked_fold
from .o07_benchmark import CONTROL
from .o08_cpa import FIT, REVISION, fit_native, upstream
from .prefix_models import runtime_lock


METHOD = "B11"
VALIDATION_FRACTION = 0.25


def partitions(labels, vocabulary, seed):
    rng = np.random.default_rng(seed)
    split = np.full(len(labels), "train", dtype="<U10")
    if set(labels) != set(vocabulary):
        raise ValueError("O03 CPA fitting data do not match the frozen vocabulary")
    for label in vocabulary:
        rows = np.flatnonzero(labels == label)
        if len(rows) < 4:
            raise ValueError(f"O03 CPA needs enough fit cells for validation: {label}")
        split[rng.permutation(rows)[:max(1, int(len(rows) * VALIDATION_FRACTION))]] = "validation"
    return split


def fit(cpa, keys, training, spec, seed, device):
    labels = training["targets"]
    split = partitions(labels, spec["training_targets"], seed)
    obs = pd.DataFrame({"condition": labels, "dose": np.where(labels == CONTROL, "0.0", "1.0"), "split": split},
                       index=[f"cell-{i}" for i in range(len(labels))])
    predict, weights = fit_native(cpa, keys, training["expression"], obs, spec["features"], seed,
                                  control=CONTROL, constituents=1, device=device)
    return predict, weights, {label: int(((labels == label) & (split == "validation")).sum())
                               for label in spec["training_targets"]}


def transfer(predict, controls, vocabulary, code, device):
    def reference(label):
        if label == CONTROL:
            return controls
        return predict({"controls": controls, "conditions": np.full(len(controls), label)})

    result = torch.zeros(controls.shape, device=device, dtype=torch.float64)
    for label, weight in zip(vocabulary, code, strict=True):
        if weight:
            result.add_(torch.as_tensor(reference(label), device=device, dtype=torch.float64), alpha=float(weight))
    return result


def score(predict, arrays, vocabulary, codes, device):
    distances = {budget: {} for budget in BUDGETS}
    for target, code in codes.items():
        pools = {}
        for role in ("support-1", "query"):
            inputs = arrays[f"{role}-inputs"]
            rows = inputs["targets"] == target
            measured = torch.as_tensor(arrays[f"{role}-truth"]["expression"][rows], device=device, dtype=torch.float64)
            pools[role] = (transfer(predict, inputs["controls"][rows], vocabulary, code, device), measured)
        guess, truth = pools["query"]
        support_guess, support_truth = pools["support-1"]
        distances[0][target] = energy(truth, guess)
        distances[1][target] = energy(truth, guess + (support_truth - support_guess).mean(dim=0))
    points = [{"budget": budget, "query_macro_energy": mean(distances[budget].values()), "by_target": distances[budget]}
              for budget in BUDGETS]
    return {"points": points, "budget_auc": budget_auc(
            [(row["budget"], row["query_macro_energy"]) for row in points], max_budget=BUDGETS[-1])}


def run(inputs, source, graph_path, output):
    device, lock = runtime_lock("B03", "cuda")
    if str(torch.__version__) != "2.0.0+cu118" or torch.version.cuda != "11.8":
        raise ValueError("O03 CPA needs the pinned CUDA 11.8 PyTorch build")
    packages = ("torchaudio", "pandas", "scipy", "scvi-tools", "pytorch-lightning", "anndata")
    lock["packages"].update({name: metadata.version(name) for name in packages})
    cpa, keys = upstream(source)
    source_spec = inputs / "run-spec.json"
    spec = read_document(source_spec)
    if (spec["source"], spec["task"], spec["variant"], tuple(spec["budgets"])) != (SOURCE, "B", VARIANT, BUDGETS):
        raise ValueError("Expected the frozen O03 unseen-target protocol")
    graph = read_graph(graph_path, {*spec["targets"], CONTROL})
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"source": SOURCE, "task": "B", "method": METHOD, "upstream_revision": REVISION,
               "benchmark_spec_sha256": file_sha256(source_spec), "source_sha256": file_sha256(Path(__file__)),
               "go_graph_sha256": GO_SHA256, "budgets": BUDGETS, "fit": FIT,
               "validation_fraction_per_fit_target": VALIDATION_FRACTION,
               "transfer": "Combine known target CPA predictions with fixed GO weights; matched control at fallback.",
               "support_update": "Mean residual within each target in its independent support library."}, freeze=True)
    folds = {}
    for number in range(1, len(spec["folds"]) + 1):
        _, _, fold, _ = checked_fold(inputs / f"fold-{number}.json")
        vocabulary = fold["training_targets"]
        codes, usage = unseen_codes(graph, vocabulary, fold["heldout_targets"])
        arrays = {role: checked_array(inputs, fold, number, role) for role in fold["matrices"]}
        print(f"O03 B11 fold {number} fitting on {lock['cuda']['device_name']}", flush=True)
        predict, weights, validation = fit(cpa, keys, arrays["fit"], fold, SEED + number, device.type)
        metrics = score(predict, arrays, vocabulary, codes, device)
        folds[str(number)] = metrics["budget_auc"]
        checkpoint = output / f"B11.fold-{number}.pt"
        pending = checkpoint.with_suffix(".pt.tmp")
        torch.save({**weights, "fold": number}, pending)
        pending.replace(checkpoint)
        write_json(output / f"B11.fold-{number}.metrics.json", {"fold": number, "validation_counts": validation,
                   "query_code_basis": usage, "query_codes": {tag: code.tolist() for tag, code in codes.items()}, **metrics})
        print(f"O03 B11 fold {number} budget AUC {folds[str(number)]:.6f}", flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "B", "method": METHOD, "variant": VARIANT,
                                         "folds": folds, "macro_budget_auc": mean(folds.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--go-graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs.resolve(), args.source.resolve(), args.go_graph, args.output)


if __name__ == "__main__":
    main()
