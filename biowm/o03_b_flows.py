"""Score shared endpoint transport adaptations on the frozen O03 B folds."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from . import m04_mioflow, m04_scnode
from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .metrics import budget_auc
from .o02_benchmark import SEED, file_sha256
from .o03_b_h100 import energy
from .o03_perturbation import BUDGETS, SOURCE, VARIANT, checked_array, checked_fold


MODELS = {model.METHOD: model for model in (m04_scnode, m04_mioflow)}
REVISIONS = {"B09": m04_scnode.SCNODE_REVISION, "B10": m04_mioflow.MIOFLOW_REVISION}
TRANSPORT_INTERVAL = 1.0
ADAPTATION = "shared_endpoint_transport_with_groupwise_support"


def directories(inputs, method):
    primary = inputs / f"{method}-shared-flow-h100"
    return primary, primary.with_name(f"{primary.name}-replay")


def fit_populations(implementation, data, labels, device, seed):
    if set(data["targets"]) != set(labels):
        raise ValueError("O03 training populations differ from the frozen target split")
    pairs = []
    for label in labels:
        eligible = data["targets"] == label
        pairs.append((data["controls"][eligible], data["expression"][eligible], TRANSPORT_INTERVAL))
    if implementation is m04_mioflow:
        cells = sum(len(initial) + len(outcome) for initial, outcome, _ in pairs)
        return implementation.fit(pairs, device, seed, manifold_cells=min(implementation.MANIFOLD_CELLS, cells))
    return implementation.fit(pairs, device, seed)


@torch.inference_mode()
def score(implementation, model, arrays, labels, device, seed):
    torch.manual_seed(seed)
    by_budget = {budget: {} for budget in BUDGETS}
    for role in ("query", "support-1"):
        if set(arrays[f"{role}-inputs"]["targets"]) != set(labels):
            raise ValueError(f"O03 {role} does not contain the frozen held-out groups")
    for label in labels:
        predictions = {}
        for role in ("query", "support-1"):
            inputs = arrays[f"{role}-inputs"]
            rows = inputs["targets"] == label
            predicted = implementation.predict(model, inputs["controls"][rows], TRANSPORT_INTERVAL, device).double()
            observed = torch.as_tensor(arrays[f"{role}-truth"]["expression"][rows], device=device, dtype=torch.float64)
            predictions[role] = predicted, observed
        guess, truth = predictions["query"]
        support_guess, support_truth = predictions["support-1"]
        by_budget[0][label] = energy(truth, guess)
        by_budget[1][label] = energy(truth, guess + (support_truth - support_guess).mean(dim=0))
    points = [{"budget": budget, "query_macro_energy": mean(by_budget[budget].values()), "by_target": by_budget[budget]}
              for budget in BUDGETS]
    return {"points": points, "budget_auc": budget_auc([(p["budget"], p["query_macro_energy"]) for p in points],
                                                       max_budget=BUDGETS[-1])}


def fit_spec(inputs, method):
    sources = Path(__file__), Path(MODELS[method].__file__), Path(__file__).with_name("o02_benchmark.py")
    return {"source": SOURCE, "task": "B", "variant": VARIANT, "method": method, "adaptation": ADAPTATION,
            "upstream_revision": REVISIONS[method], "benchmark_spec_sha256": file_sha256(inputs / "run-spec.json"),
            "source_code_sha256": {p.name: file_sha256(p) for p in sources}, "seed": SEED, "budgets": list(BUDGETS),
            "fit": "Independent matched control and treated populations grouped within the measured fit library.",
            "transport_interval": TRANSPORT_INTERVAL, "transport_unit": "normalized endpoint coordinate",
            "zero_budget_input": "Matched query controls and a shared fitted transport.",
            "support_update": "Mean residual within each held-out group in the separately measured support library."}


def run(inputs, output, method, spec):
    model_runner = MODELS[method]
    device, lock = model_runner.runtime()
    if device.type != "cuda" or "H100" not in lock["cuda"]["device_name"]:
        raise ValueError("The O03 B transport run requires a visible H100")
    output.mkdir(exist_ok=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", fit_spec(inputs, method), freeze=True)
    folds = {}
    for key in sorted(spec["folds"], key=int):
        _, _, fold, number = checked_fold(inputs / f"fold-{key}.json")
        if str(number) != key:
            raise ValueError("O03 B fold reference does not match the frozen split")
        weight, result = output / f"{method}.fold-{key}.pt", output / f"{method}.fold-{key}.metrics.json"
        if not (weight.is_file() and result.is_file()):
            arrays = {role: checked_array(inputs, fold, number, role) for role in fold["matrices"]}
            seed = SEED + number
            print(f"O03 B {method} {output.name} fitting fold {key} on {lock['cuda']['device_name']}", flush=True)
            model, losses = fit_populations(model_runner, arrays["fit"], fold["training_targets"], device, seed)
            measured = score(model_runner, model, arrays, fold["heldout_targets"], device, seed)
            pending = weight.with_suffix(".pt.tmp")
            torch.save({"fold": number, "state_dict": model.cpu().state_dict()}, pending)
            pending.replace(weight)
            write_json(result, {"fold": number, "libraries": fold["libraries"], "training_loss": losses, **measured}, freeze=True)
        folds[key] = {method: read_document(result)["budget_auc"]}
        print(f"O03 B {method} {output.name} fold {key}: budget AUC {folds[key][method]:.8f}", flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "B", "variant": VARIANT, "method": method,
               "folds": folds, "adaptation": ADAPTATION}, freeze=True)


def verify(inputs, method, spec):
    primary, replay = directories(inputs, method)
    for file in ("fit-spec.json", "runtime-lock.json", "summary.json"):
        if (primary / file).read_bytes() != (replay / file).read_bytes():
            raise ValueError(f"O03 B {method} differs between runs in {file}")
    lock = read_document(primary / "runtime-lock.json")
    summary = read_document(primary / "summary.json")
    reference = inputs / "b-go-acceptance.json"
    baseline = read_document(reference)
    configuration = read_document(primary / "fit-spec.json")
    if (configuration != fit_spec(inputs, method) or lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"] or
            set(summary["folds"]) != set(spec["folds"]) or baseline["status"] != "h100_replay_verified" or
            baseline["frozen_protocol_sha256"] != configuration["benchmark_spec_sha256"] or set(baseline["folds"]) != set(spec["folds"])):
        raise ValueError(f"O03 B {method} does not bind the frozen H100 comparisons")
    rows = {}
    for key, fold in spec["folds"].items():
        filename = f"{method}.fold-{key}.metrics.json"
        checkpoint = f"{method}.fold-{key}.pt"
        row = read_document(primary / filename)
        points = row["points"]
        curve = [(point["budget"], point["query_macro_energy"]) for point in points]
        if (row["fold"] != int(key) or row["libraries"] != fold["libraries"] or tuple(b for b, _ in curve) != BUDGETS or
                any(set(p["by_target"]) != set(fold["heldout_targets"]) or mean(p["by_target"].values()) != p["query_macro_energy"]
                    for p in points) or row["budget_auc"] != budget_auc(curve, max_budget=BUDGETS[-1]) or
                row["budget_auc"] != summary["folds"][key][method] or (primary / filename).read_bytes() != (replay / filename).read_bytes() or
                not equal_checkpoint(primary / checkpoint, replay / checkpoint)):
            raise ValueError(f"O03 B {method} does not reproduce the frozen fold {key}")
        matched = baseline["comparisons"]["matched_control"]["fold_scores"][key]["budget_auc"]
        train_mean = baseline["comparisons"]["training_mean"]["fold_scores"][key]["budget_auc"]
        rows[key] = {"fit_repeat": fold["fit_repeat"], "query_groups": len(fold["heldout_targets"]), "budget_auc": row["budget_auc"],
                     "budget_0_energy": curve[0][1], "budget_1_energy": curve[1][1], "matched_control_auc": matched,
                     "training_mean_auc": train_mean, "metrics_sha256": file_sha256(primary / filename)}
    differences = [row["budget_auc"] - row["matched_control_auc"] for row in rows.values()]
    write_json(inputs / f"{method}.shared-flow-verification.json", {"status": "h100_replay_verified", "source": SOURCE, "task": "B",
               "variant": VARIANT, "method": method, "adaptation": ADAPTATION, "reference_receipt_sha256": file_sha256(reference),
               "benchmark_spec_sha256": configuration["benchmark_spec_sha256"], "runtime": lock["cuda"]["device_name"], "folds": rows,
               "mean_budget_auc": mean(row["budget_auc"] for row in rows.values()), "mean_paired_difference": mean(differences),
               "paired_difference_sample_sd": stdev(differences), "folds_better_than_matched_control": sum(value < 0 for value in differences),
               "folds_improved_after_support": sum(row["budget_1_energy"] < row["budget_0_energy"] for row in rows.values())}, freeze=True)
    print(f"O03 B {method}: all {len(rows)} H100 folds independently reproduced", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=sorted(MODELS), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--phase", choices=("primary", "replay", "verify"), required=True)
    args = parser.parse_args()
    inputs = args.inputs.resolve()
    spec = read_document(inputs / "run-spec.json")
    if (spec["source"], spec["task"], spec["variant"], tuple(spec["budgets"])) != (SOURCE, "B", VARIANT, BUDGETS):
        raise ValueError("O03 B expects the frozen unseen-target input")
    with (inputs / f".{args.method}-shared-flow-phase.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            verify(inputs, args.method, spec)
        else:
            primary, replay = directories(inputs, args.method)
            run(inputs, primary if args.phase == "primary" else replay, args.method, spec)


if __name__ == "__main__":
    main()
