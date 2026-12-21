"""Run native CPA or State on the frozen O07 known-target acquisition split."""

import argparse
from contextlib import contextmanager
import fcntl
from importlib import metadata
import os
from pathlib import Path
import platform

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .metrics import budget_auc
from .o02_benchmark import file_sha256, population_distance
from .o07_adapter import KNOWN_TARGET, adapter, confirm_known_membership
from .o07_benchmark import CONTROL, SEED


BUDGETS = (0, 1, 2)


@contextmanager
def run_lock(path):
    with path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def protocol(inputs):
    pointer_path = inputs / "dataset-fold-1.json"
    data = adapter()
    pointer, _, spec, fold = data.load_fold(pointer_path)
    if (spec["source"], spec["task"], spec["variant"], tuple(spec["budgets"])) != ("O07", "B", KNOWN_TARGET, BUDGETS):
        raise ValueError("Use the frozen O07 known-target acquisition split")
    if pointer["fold"] != "1" or set(fold["query_targets"]) != set(fold["training_targets"]):
        raise ValueError("O07 fit and query must have the same target panel")
    confirm_known_membership(fold, [spec["query_pool"], *spec["support_reveal_order"]])
    return data, pointer_path, pointer, fold


def fit_cpa(train, validation, fold, source, seed, device):
    import pandas as pd

    from .o08_cpa import fit_native, upstream

    expression, labels, partitions = [], [], []
    for name, rows, ids in (("train", train, fold["training_matched_control_ids"]),
                            ("validation", validation, fold["validation"]["matched_control_cell_ids"])):
        _, first_rows = np.unique(ids, return_index=True)
        controls = rows["controls"][np.sort(first_rows)]
        expression.extend((rows["expression"], controls))
        labels.extend(rows["targets"].tolist())
        labels.extend([CONTROL] * len(controls))
        partitions.extend([name] * (len(rows["targets"]) + len(controls)))
    obs = pd.DataFrame({"condition": labels, "dose": ["0.0" if label == CONTROL else "1.0" for label in labels],
                        "split": partitions}, index=[f"cell-{i}" for i in range(len(labels))])
    predictor, checkpoint = fit_native(*upstream(source), np.concatenate(expression), obs, fold["features"], seed,
                                       control=CONTROL, constituents=1, device=device)

    def predict(controls, labels):
        return predictor({"controls": controls, "conditions": labels})

    return predict, checkpoint


def fit_state(train, features, seed, device):
    from .o08_state import transform
    from .o10_benchmark import make_state_model
    from .population_state import BATCH, CELL_SET, LEARNING_RATE, STEPS, WEIGHT_DECAY

    labels = np.unique(train["targets"])
    vocabulary = {name: index for index, name in enumerate(labels.tolist())}
    groups = [np.flatnonzero(train["targets"] == label) for label in labels]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = make_state_model(len(features), CELL_SET, len(labels), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    condition = torch.eye(len(labels), dtype=torch.float32, device=device)
    print(f"B13 training on {len(labels)} targets for {STEPS} steps", flush=True)
    for step in range(STEPS):
        chosen = rng.integers(len(labels), size=BATCH)
        rows = [np.stack([rng.choice(groups[i], CELL_SET, replace=len(groups[i]) < CELL_SET) for i in chosen])
                for _ in range(2)]
        observed = torch.as_tensor(train["controls"][rows[0]], device=device)
        measured = torch.as_tensor(train["expression"][rows[1]], device=device)
        estimate = transform(model, observed, condition[torch.as_tensor(chosen, device=device)])
        loss = model._compute_distribution_loss(estimate, measured).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite State distribution loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step == 0 or (step + 1) % 48 == 0:
            print(f"B13 completed {step + 1}/{STEPS} steps, loss {loss.item():.6f}", flush=True)
    model.eval()

    def predict(controls, labels):
        estimates = np.empty_like(controls)
        with torch.inference_mode():
            for name in sorted(set(labels)):
                rows = np.flatnonzero(labels == name)
                padded = np.resize(rows, ((len(rows) + CELL_SET - 1) // CELL_SET) * CELL_SET)
                observed = torch.as_tensor(controls[padded], device=device).reshape(-1, CELL_SET, len(features))
                indicators = condition[vocabulary[name]].expand(len(observed), -1)
                estimates[rows] = transform(model, observed, indicators).reshape(-1, len(features))[:len(rows)].cpu().numpy()
        return estimates

    return predict, {"state_dict": model.state_dict(), "target_codes": vocabulary, "feature_ids": features}


def energy_by_target(labels, measured, predicted):
    if predicted.shape != measured.shape or not np.isfinite(predicted).all():
        raise ValueError("A method returned invalid O07 predictions")
    return {name: float(population_distance(measured[labels == name], predicted[labels == name]))
            for name in sorted(set(labels))}


def evaluate(data, path, pointer, fold, predict, training_mean, method):
    def predicted(role):
        inputs = data.load_array(path, pointer, f"{role}-inputs")
        truth = data.load_array(path, pointer, f"{role}-truth")["expression"]
        if set(inputs["targets"]) != set(fold["query_targets"]):
            raise ValueError(f"O07 {role} lacks part of the frozen target panel")
        estimate = predict(inputs["controls"], inputs["targets"])
        if estimate.shape != truth.shape or not np.isfinite(estimate).all():
            raise ValueError(f"Method predictions do not match O07 {role}")
        return inputs["targets"], truth, estimate

    labels, truth, estimate = predicted("query")
    baseline = energy_by_target(labels, truth, np.broadcast_to(training_mean, truth.shape))
    curves = {method: [], "mean": []}
    residuals = []
    adjusted = estimate
    for budget in BUDGETS:
        if budget:
            tags, measured, guesses = predicted(f"support-{budget}")
            residuals.append({tag: (measured[tags == tag] - guesses[tags == tag]).mean(0) for tag in set(tags)})
            adjusted = estimate + np.stack([np.mean([r[tag] for r in residuals], axis=0) for tag in labels])
        for key, scores in ((method, energy_by_target(labels, truth, adjusted)), ("mean", baseline)):
            curves[key].append({"budget": budget, "energy_distance": float(np.mean(list(scores.values()))),
                                "energy_distance_by_arm": scores})
    return {name: {"budgets": points, "budget_auc": budget_auc(
        [(p["budget"], p["energy_distance"]) for p in points], max_budget=BUDGETS[-1])
    } for name, points in curves.items()}


def method_runtime(method, source):
    if method == "B13":
        from .o10_benchmark import LAYERS, STATE_REVISION, WIDTH
        from .population_state import BATCH, CELL_SET, LEARNING_RATE, STEPS, WEIGHT_DECAY, runtime

        device, lock = runtime()
        return device, lock, {"revision": STATE_REVISION, "width": WIDTH, "layers": LAYERS, "cell_set": CELL_SET,
                              "steps": STEPS, "batch_size": BATCH, "learning_rate": LEARNING_RATE,
                              "weight_decay": WEIGHT_DECAY, "incomplete_set": "repeat same-target references and crop"}

    from .o08_cpa import FIT, REVISION

    if source.name != REVISION or not (source / "cpa" / "_model.py").is_file():
        raise ValueError("Use the pinned CPA source revision")
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("CPA requires a visible H100")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    selected = ("torch", "torchaudio", "numpy", "scipy", "scvi-tools", "pytorch-lightning", "anndata")
    lock = {"python": platform.python_version(), "device": "cuda", "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "packages": {name: metadata.version(name) for name in selected}, "deterministic_algorithms": True}
    return "cuda", lock, {"revision": REVISION, **FIT, "validation": "separate frozen acquisition date",
                          "control": "one copy of each matched control ID per partition"}


def run(inputs, output, source, method):
    data, path, pointer, fold = protocol(inputs)
    device, runtime, model = method_runtime(method, source)
    lock = {"method": method, "variant": KNOWN_TARGET, "seed": SEED + 1, "model": model,
            "input_pointer_sha256": file_sha256(path),
            "source_code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in (
                "o07_known_models.py", "o07_adapter.py", "o08_cpa.py" if method == "B11" else "o08_state.py")},
            "support_update": "each revealed pool contributes an equally weighted target-specific mean residual"}
    write_json(output / "fit-spec.json", lock, freeze=True)
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    if (output / "summary.json").is_file():
        if not all((output / f"{method}.fold-1{suffix}").stat().st_size for suffix in (".pt", ".metrics.json")):
            raise ValueError("Existing completed O07 run lacks its fold artifacts")
        print(f"{method} already has completed outputs at {output}", flush=True)
        return
    train = data.load_array(path, pointer, "fit")
    validation = data.load_array(path, pointer, "validation")
    for role, rows in (("fit", train), ("validation", validation)):
        if set(rows["targets"]) != set(fold["training_targets"]) or not np.isfinite(rows["expression"]).all():
            raise ValueError(f"Invalid frozen O07 {role} arrays")
    print(f"O07 {method} fit started, {len(train['targets'])} fit rows, {len(validation['targets'])} validation rows", flush=True)
    if method == "B11":
        predict, weights = fit_cpa(train, validation, fold, source, SEED + 1, device)
    else:
        predict, weights = fit_state(train, fold["features"], SEED + 1, device)
    diagnostics = energy_by_target(validation["targets"], validation["expression"],
                                   predict(validation["controls"], validation["targets"]))
    scores = evaluate(data, path, pointer, fold, predict, train["training_mean"], method)
    metrics = {"fold": 1, "validation_energy_distance": float(np.mean(list(diagnostics.values()))),
               "training_cells": len(train["targets"]), "query_targets": len(fold["query_targets"]), "scores": scores}
    partial = output / f"{method}.fold-1.pt.tmp"
    weights["state_dict"] = {name: value.detach().cpu() for name, value in weights["state_dict"].items()}
    torch.save({"method": method, "fold": 1, **weights}, partial)
    partial.replace(output / f"{method}.fold-1.pt")
    write_json(output / f"{method}.fold-1.metrics.json", metrics)
    summary = {"source": "O07", "task": "B", "method": method, "variant": KNOWN_TARGET,
               "folds": {"1": {name: score["budget_auc"] for name, score in scores.items()}}}
    write_json(output / "summary.json", summary)
    print(f"O07 {method} completed, budget AUC {summary['folds']['1']}", flush=True)


def verify_replay(inputs, method):
    first = inputs / f"{method}-h100"
    second = inputs / f"{method}-h100-replay"
    for name in ("summary.json", "fit-spec.json", "runtime-lock.json", f"{method}.fold-1.metrics.json"):
        if read_document(first / name) != read_document(second / name):
            raise ValueError(f"O07 independent replay differs in {name}")
    name = f"{method}.fold-1.pt"
    if not equal_checkpoint(first / name, second / name):
        raise ValueError("O07 independent replay differs in checkpoint tensors")
    write_json(inputs / f"{method}-h100-replay-verification.json", {
        "source": "O07", "task": "B", "method": method, "variant": KNOWN_TARGET, "status": "passed",
        "fold": 1, "checkpoint_sha256": file_sha256(first / name)})
    print(f"O07 {method} independent replay verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("B11", "B13"), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-replay", action="store_true")
    args = parser.parse_args()
    if args.verify_replay:
        verify_replay(args.inputs, args.method)
        return
    if args.output.resolve().parent != args.inputs.resolve() or args.source is None:
        parser.error("Choose an output directory under the frozen experiment and provide the source checkout")
    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output / ".lock"):
        run(args.inputs, args.output, args.source, args.method)


if __name__ == "__main__":
    main()
