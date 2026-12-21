"""Fit and score the separately verified S09 A1 candidate on a visible H100."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean
from time import monotonic

import numpy as np
import torch

from .bergen_benchmark import EPOCHS, RIDGE, SEED, STEP_SIZE, train_windows, write_json
from .evidence import read_document
from .prefix_forecast import HISTORY, HORIZON, forecast_window
from .prefix_models import BATCH_SIZE, runtime_lock, train_data
from .registry import Registry
from .s02_benchmark import digest
from .s09_benchmark import S09
from .trajectory_models import ForecastWindow


METHODS = ("B01", "B03", "persistence")
ADDITIONAL_MODELS = ("B04", "B05")
REMAINING_MODELS = ("B02", "B06", "B07", "B08")


def fit_arx(model, history, labels):
    observed = history.observed[:, -model.lags:]
    values = history.observations[:, -model.lags:]
    design = torch.cat((torch.where(observed, values, 0), observed), dim=-1).flatten(1).double()
    measured = labels[:, 0, 0].isfinite()
    design = design[measured]
    design = torch.column_stack((design, design.new_ones(len(design))))
    truth = labels[measured, 0, 0].double()
    penalty = RIDGE * torch.eye(design.shape[1], device=design.device, dtype=design.dtype)
    penalty[-1, -1] = 0
    beta = torch.linalg.solve(design.T @ design + penalty, design.T @ truth)
    with torch.no_grad():
        model.readout.weight.copy_(beta[:-1])
        model.readout.bias.copy_(beta[-1:])


def fit_iterative(model, window, labels, method, fold, seed, *, source="S09"):
    from torch.optim.optimizer import register_optimizer_step_post_hook

    started = monotonic()
    next_report = started + 300
    updates = 0
    planned = EPOCHS * ((len(labels) + BATCH_SIZE - 1) // BATCH_SIZE)

    def report(status, now):
        print(f"{source} {method} fold {fold} {status}: {updates:,} optimizer updates, {planned:,} planned batches, "
              f"{now - started:.0f} training seconds", flush=True)

    def after_update(_optimizer, _args, _kwargs):
        nonlocal next_report, updates
        updates += 1
        now = monotonic()
        if now >= next_report:
            report("training", now)
            next_report = now + 300

    hook = register_optimizer_step_post_hook(after_update)
    try:
        train_windows(model, window, labels, seed=seed, batch_size=BATCH_SIZE)
    finally:
        hook.remove()
    report("training finished", monotonic())


@torch.inference_mode()
def score(group, models, center, scale, frame, device, *, methods=METHODS):
    values = torch.as_tensor(group.values, device=device)
    values = ((values.double() - float(center[0])) / float(scale[0])).float()
    errors = torch.zeros((len(values), len(methods)), device=device, dtype=torch.float64)
    counts = torch.zeros(len(values), device=device, dtype=torch.int64)
    omitted = torch.zeros((), device=device, dtype=torch.int64)
    for start in group.starts:
        indexes = torch.as_tensor(np.flatnonzero(group.eligible(start)), device=device)
        for batch in indexes.split(BATCH_SIZE):
            if not len(batch):
                continue
            window = forecast_window(values[batch, start:start + HISTORY + HORIZON], frame)
            truth = values[batch, start + HISTORY:start + HISTORY + HORIZON]
            mask = truth.isfinite()
            targets = mask.sum(dim=(1, 2))
            scored = targets > 0
            omitted += (~scored).sum()
            counts[batch] += scored
            predictions = [model(window)["point"] for model in models]
            predictions.append(window.observations[:, -1:].expand_as(truth))
            for column, prediction in enumerate(predictions):
                absolute = torch.where(mask, (prediction.double() - truth).abs(), 0.0).sum(dim=(1, 2))
                errors[batch, column] += absolute / targets.clamp_min(1)
    included = counts > 0
    final = (errors[included] / counts[included, None]).mean(dim=0)
    return {"normalized_mae": dict(zip(methods, final.tolist(), strict=True)),
            "scored_windows": int(counts.sum()), "scored_cells": int(included.sum()),
            "windows_without_truth": int(omitted)}


def run(manifest, baseline, output, training_methods=METHODS[:2]):
    device, lock = runtime_lock(training_methods[-1], "cuda")
    methods = (*training_methods, "persistence")
    receipt = read_document(baseline.parent / "B01.candidate-verification.json")
    spec = read_document(baseline / "run-spec.json")
    if (receipt["source"], receipt["task"], receipt["status"], receipt["primary"]) != (
            "S09", "A1", "candidate_replay_verified", baseline.name) or output.parent != baseline.parent:
        raise ValueError("Use the independently verified S09 pilot and a sibling output directory")
    adapter = S09()
    files, groups, _ = adapter.load(manifest)
    hashes = {file.local_path.name: file.sha256 for file in files}
    splits = adapter.assignments(groups)
    if (hashes, splits) != (spec["file_sha256"], spec["splits"]):
        raise ValueError("S09 H100 uses the verified data and replicate assignments")
    registry = Registry.load()
    objectives = {method: "closed-form ridge on H100" if method == "B01" else "masked forecast MSE on H100"
                  for method in training_methods}
    if len(training_methods) == 1:
        method = training_methods[0]
        method_spec = registry.method_runtimes["methods"][method]
        spec = {**spec, "method_settings": method_spec["settings"], "method_revision": method_spec["revision"],
                "numpy_seed_policy": "same fixed seed as PyTorch, plus fold"}
    write_json(output / "run-spec.json", {**spec, "methods": methods, "baseline_sha256": digest(baseline / "run-spec.json"),
               "training": {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": STEP_SIZE,
                            **objectives}}, freeze=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    folds = {}
    for fold, split in splits.items():
        filename = output / f"fold-{fold}.metrics.json"
        weights = output / f"fold-{fold}.pt"
        if filename.is_file() and weights.is_file():
            folds[fold] = read_document(filename)
            continue
        reference = read_document(baseline / f"fold-{fold}.metrics.json")
        if reference["fold_nmae"] != receipt["folds"][fold]:
            raise ValueError(f"S09 CPU reference verification differs in fold {fold}")
        center, scale = map(np.asarray, (reference["train_center"], reference["train_scale"]))
        train = [group for group in groups if split[group.id] == "train"]
        test = next(group for group in groups if split[group.id] == "test")
        window, labels = train_data(train, center, scale, adapter.frame_minutes, device)
        seed = SEED + int(fold)
        torch.manual_seed(seed)
        np.random.seed(seed)
        models = [registry.initialize_trajectory(method, observations=1, actions=0, outputs=1).to(device)
                  for method in training_methods]
        for method, model in zip(training_methods, models, strict=True):
            print(f"S09 {method} H100 fold {fold} fitting {len(labels):,} windows on {lock['cuda']['device_name']}",
                  flush=True)
            if method == "B01":
                fit_arx(model, window, labels)
            else:
                fit_iterative(model, window, labels, method, fold, seed)
            model.eval()
        result = score(test, models, center, scale, adapter.frame_minutes, device, methods=methods)
        verified = reference["acquisition_scores"][test.id]
        if any(result[name] != verified[name] for name in ("scored_windows", "scored_cells", "windows_without_truth")):
            raise ValueError(f"S09 H100 score cohort differs in fold {fold}")
        folds[fold] = result
        pending = weights.with_suffix(".pt.tmp")
        torch.save({method: model.cpu().state_dict() for method, model in zip(training_methods, models, strict=True)}, pending)
        pending.replace(weights)
        write_json(filename, result)
        print(f"S09 H100 fold {fold}, nMAE {result['normalized_mae']}", flush=True)
    write_json(output / "summary.json", {"source": "S09", "task": "A1", "folds": folds,
               "macro_nmae": {method: mean(row["normalized_mae"][method] for row in folds.values()) for method in methods}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument("--additional-models", action="store_true", help="fit B04 and B05 instead of B01 and B03")
    selection_group.add_argument("--method", choices=REMAINING_MODELS, help="fit one of the remaining A1 methods")
    args = parser.parse_args()
    output, baseline = args.output.resolve(), args.baseline.resolve()
    if output in {baseline, baseline.with_name(baseline.name + "-replay")}:
        parser.error("Use a separate H100 candidate output directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection = ADDITIONAL_MODELS if args.additional_models else METHODS[:2]
        if args.method:
            selection = (args.method,)
        run(args.manifest.resolve(), baseline, output, selection)


if __name__ == "__main__":
    main()
