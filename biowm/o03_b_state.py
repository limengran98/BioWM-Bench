"""Fit a State candidate on O03 B using fixed GO similarities for unseen labels."""

import argparse
from collections import defaultdict
import csv
import fcntl
from math import sqrt
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .metrics import budget_auc
from .o02_benchmark import SEED, file_sha256
from .o03_b_h100 import energy
from .o03_perturbation import BUDGETS, SOURCE, VARIANT, checked_array, checked_fold
from .o07_benchmark import CONTROL
from .o08_state import transform
from .o10_benchmark import STATE_REVISION, make_state_model
from .population_state import BATCH, CELL_SET, LEARNING_RATE, STEPS, WEIGHT_DECAY, runtime


METHOD = "B13"
GO_SHA256 = "ad469c852ba9b8b5489749c7987467687aa566598fc0706fd7232aa27edce27b"


def read_graph(path, targets):
    if file_sha256(path) != GO_SHA256:
        raise ValueError("O03 State requires the checked public GO graph")
    neighbors = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            left, right = row["source"], row["target"]
            if left == right or (left not in targets and right not in targets):
                continue
            weight = float(row["importance"])
            for node, neighbor in ((left, right), (right, left)):
                if node in targets:
                    neighbors[node][neighbor] = max(neighbors[node].get(neighbor, 0.0), weight)
    return neighbors


def similarity(left, right):
    norms = sum(x*x for x in left.values()) * sum(x*x for x in right.values())
    return sum(left[key] * right[key] for key in sorted(left.keys() & right.keys())) / sqrt(norms) if norms else 0.0


def unseen_codes(graph, training, held_out):
    codes, usage = {}, {}
    for target in held_out:
        row = graph.get(target, {})
        weights = np.asarray([row.get(known, 0.0) for known in training], dtype=np.float32)
        basis = "direct_go_similarity"
        if not weights.any():
            weights = np.asarray([similarity(row, graph.get(known, {})) for known in training], dtype=np.float32)
            basis = "go_profile_cosine"
        if not weights.any():
            weights[training.index(CONTROL)] = 1.0
            basis = "control_fallback"
        codes[target] = weights / weights.sum()
        usage[target] = basis
    return codes, usage


def fit(train, vocabulary, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    controls = torch.as_tensor(train["controls"], device=device)
    outcomes = torch.as_tensor(train["expression"], device=device)
    groups = [torch.as_tensor(np.flatnonzero(train["targets"] == target), device=device) for target in vocabulary]
    if not groups or any(not len(group) for group in groups):
        raise ValueError("O03 State fitting is missing a frozen training group")
    identity = torch.eye(len(vocabulary), device=device)
    model = make_state_model(controls.shape[1], CELL_SET, len(vocabulary), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for step in range(STEPS):
        chosen = torch.randint(len(groups), (BATCH,), generator=generator, device=device)
        rows = [torch.stack([groups[i][torch.randint(len(groups[i]), (CELL_SET,), generator=generator, device=device)]
                             for i in chosen.tolist()]) for _ in range(2)]
        prediction = transform(model, controls[rows[0]], identity[chosen])
        loss = model._compute_distribution_loss(prediction, outcomes[rows[1]]).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite O03 State distribution loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step == 0 or (step + 1) % 48 == 0:
            print(f"O03 State {step + 1}/{STEPS} H100 updates, loss {float(loss.detach()):.6f}", flush=True)
    return model.eval()


@torch.inference_mode()
def estimate(model, observations, code):
    count, width = observations.shape
    row = torch.arange(((count + CELL_SET - 1) // CELL_SET) * CELL_SET, device=observations.device) % count
    packed = observations[row].reshape(-1, CELL_SET, width)
    condition = torch.as_tensor(code, device=observations.device).expand(len(packed), -1)
    return transform(model, packed, condition).reshape(-1, width)[:count].double()


def score(model, arrays, codes, device):
    by_budget = {budget: {} for budget in BUDGETS}
    support = arrays["support-1-inputs"]
    query = arrays["query-inputs"]
    for target, code in codes.items():
        observed = {}
        for name, part in (("support-1", support), ("query", query)):
            rows = part["targets"] == target
            controls = torch.as_tensor(part["controls"][rows], device=device)
            measured = torch.as_tensor(arrays[f"{name}-truth"]["expression"][rows], device=device).double()
            observed[name] = (estimate(model, controls, code), measured)
        prediction, truth = observed["query"]
        support_pred, support_truth = observed["support-1"]
        correction = (support_truth - support_pred).mean(dim=0)
        by_budget[0][target] = energy(truth, prediction)
        by_budget[1][target] = energy(truth, prediction + correction)
    curve = [{"budget": budget, "query_macro_energy": mean(by_budget[budget].values()), "by_target": by_budget[budget]}
             for budget in BUDGETS]
    return {"points": curve, "budget_auc": budget_auc(
        [(point["budget"], point["query_macro_energy"]) for point in curve], max_budget=BUDGETS[-1])}


def run(inputs, graph_path, output):
    device, lock = runtime()
    source_spec = inputs / "run-spec.json"
    spec = read_document(source_spec)
    if (spec["source"], spec["task"], spec["variant"], tuple(spec["budgets"])) != (SOURCE, "B", VARIANT, BUDGETS):
        raise ValueError("Expected the frozen O03 unseen-target protocol")
    graph = read_graph(graph_path, {*spec["targets"], CONTROL})
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"source": SOURCE, "task": "B", "method": METHOD, "upstream_revision": STATE_REVISION,
               "benchmark_spec_sha256": file_sha256(source_spec), "source_sha256": file_sha256(Path(__file__)),
               "go_graph_sha256": GO_SHA256, "budgets": BUDGETS, "training_steps": STEPS, "batch": BATCH,
               "cell_set": CELL_SET, "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
               "unseen_conditions": "Normalized GO direct edges, shared GO-neighbor cosine, then the control code.",
               "support_update": "Mean residual within each target in its independent support library."}, freeze=True)
    folds = {}
    for number in range(1, len(spec["folds"]) + 1):
        _, _, fold, _ = checked_fold(inputs / f"fold-{number}.json")
        vocabulary = fold["training_targets"]
        codes, usage = unseen_codes(graph, vocabulary, fold["heldout_targets"])
        arrays = {name: checked_array(inputs, fold, number, name) for name in fold["matrices"]}
        print(f"O03 B13 fold {number} fitting on {lock['cuda']['device_name']}", flush=True)
        model = fit(arrays["fit"], vocabulary, device, SEED + number)
        metrics = score(model, arrays, codes, device)
        folds[str(number)] = metrics["budget_auc"]
        file = output / f"B13.fold-{number}.pt"
        pending = file.with_suffix(".pt.tmp")
        torch.save({"state_dict": model.cpu().state_dict(), "vocabulary": vocabulary, "fold": number}, pending)
        pending.replace(file)
        write_json(output / f"B13.fold-{number}.metrics.json", {"fold": number, "query_code_basis": usage,
                   "query_codes": {target: code.tolist() for target, code in codes.items()}, **metrics})
        print(f"O03 B13 fold {number} budget AUC {folds[str(number)]:.6f}", flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "B", "method": METHOD, "variant": VARIANT,
                                         "folds": folds, "macro_budget_auc": mean(folds.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--go-graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs.resolve(), args.go_graph, args.output)


if __name__ == "__main__":
    main()
