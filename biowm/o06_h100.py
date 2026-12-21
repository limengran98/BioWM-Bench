"""Score O06 held-out endpoint times with the native H100 population models."""

import argparse
import fcntl
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .o02_benchmark import FIT_CELLS_PER_TIME, SCORED_CELLS, SEED, file_sha256
from .o06_benchmark import FOLDS, SOURCE, VARIANT, adapter, checked_fold


METHODS = ("B09", "B10", "B11", "B13")
MINUTES_PER_HOUR = 60


def implementation_for(method):
    if method == "B09":
        from . import m04_scnode

        return m04_scnode
    if method == "B10":
        from . import m04_mioflow

        return m04_mioflow
    if method == "B11":
        from . import population_cpa

        return population_cpa
    from . import population_state

    return population_state


def fit_and_predict(implementation, method, train, times, names, target, device, seed):
    rng = np.random.default_rng(seed)
    origin = times[-1]
    if method == "B13":
        samples, weights, losses = implementation.fit_snapshots(train, times, target, seed, device)
        return torch.from_numpy(samples), weights, losses, times[0]
    if method == "B11":
        origin = times[0]
        snapshots = []
        for population, elapsed in zip(train, times, strict=True):
            validate = np.zeros(len(population), dtype=bool)
            validate[rng.choice(len(population), len(population) // 5, replace=False)] = True
            snapshots.append((population, elapsed / MINUTES_PER_HOUR, validate))
        model, losses = implementation.fit_snapshots(snapshots, names, device, seed)
    else:
        pairs = [(train[i], train[j], (times[j] - times[i]) / MINUTES_PER_HOUR)
                 for i, j in combinations(range(len(times)), 2)]
        if method == "B10":
            manifold_cells = min(implementation.MANIFOLD_CELLS, 2 * FIT_CELLS_PER_TIME * len(pairs))
            model, losses = implementation.fit(pairs, device, seed, manifold_cells=manifold_cells)
        else:
            model, losses = implementation.fit(pairs, device, seed)
    visible = train[times.index(origin)]
    initial = visible[np.random.default_rng(seed).choice(len(visible), SCORED_CELLS, replace=False)]
    with torch.inference_mode():
        samples = implementation.predict(model, initial, (target - origin) / MINUTES_PER_HOUR, device).cpu().clone()
    return samples, model.cpu().state_dict(), losses, origin


def energy(truth, prediction, device):
    estimate = torch.as_tensor(prediction, dtype=torch.float64, device=device)
    truth = torch.as_tensor(truth, dtype=torch.float64, device=device)
    if estimate.shape != truth.shape or not torch.isfinite(estimate).all():
        raise ValueError("O06 forecast differs from the frozen sample shape or contains nonfinite values")
    distance = 2 * torch.cdist(truth, estimate).mean()
    distance -= torch.cdist(truth, truth).mean() + torch.cdist(estimate, estimate).mean()
    return float(distance.clamp_min(0))


def run(inputs, output, method):
    implementation = implementation_for(method)
    device, runtime = implementation.runtime()
    dataset = adapter()
    spec = inputs / "run-spec.json"
    descriptions = {target: inputs / f"dataset-fold-{target}.json" for target in FOLDS}
    sources = (Path(__file__), Path(implementation.__file__), Path(__file__).with_name("o06_benchmark.py"))
    write_json(output / "fit-spec.json", {"method": method, "benchmark_sha256": file_sha256(spec), "seed": SEED,
               "descriptors_sha256": {t: file_sha256(d) for t, d in descriptions.items()},
               "source_code_sha256": {file.name: file_sha256(file) for file in sources},
               "scoring": "GPU energy distance over 256 predicted cells and 256 measured cells",
               "fit_visible": "strictly earlier unpaired RNA snapshots", "model_time_unit": "hours"}, freeze=True)
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    folds = {}
    for target, description in descriptions.items():
        metric = output / f"{method}.fold-{target}.metrics.json"
        checkpoint = output / f"{method}.fold-{target}.pt"
        if metric.is_file() and checkpoint.is_file():
            folds[target] = read_document(metric)["energy_distance"]
            continue
        _, _, selection, _ = checked_fold(description)
        times, names = selection["train_minutes"], selection["selected_gene_ids"]
        fit = list(dataset.examples(description, "A2", VARIANT, "train"))
        train = [fit[0][0].observations[0].values, *(truth.value[0] for _, truth in fit)]
        seed = SEED + target
        print(f"O06 {method} fitting {times} minutes for held-out {target} on {device}", flush=True)
        sample, weights, losses, origin = fit_and_predict(implementation, method, train, times, names, target, device, seed)
        (_, label), = dataset.examples(description, "A2", VARIANT, "test")
        truth = label.value[0]
        estimates = {method: sample}
        if method == "B09":
            chosen = np.random.default_rng(seed).choice(len(train[-1]), SCORED_CELLS, replace=False)
            estimates.update(persistence=train[-1][chosen], mean=np.tile(np.concatenate(train).mean(axis=0), (len(truth), 1)))
        folds[target] = {name: energy(truth, values, device) for name, values in estimates.items()}
        pending = checkpoint.with_suffix(".pt.tmp")
        torch.save({"method": method, "target_minute": target, "state_dict": weights,
                    "prediction_sample": sample, "features": names}, pending)
        pending.replace(checkpoint)
        write_json(metric, {"target_minute": target, "initial_minute": origin, "scored_cells": len(truth),
                            "energy_distance": folds[target], "training_losses": losses})
        print(f"O06 {method} {target} minutes {folds[target]}", flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "A2", "variant": VARIANT,
                                         "method": method, "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs, output = args.inputs.resolve(), args.output.resolve()
    if output.parent != inputs:
        parser.error("Select an output subdirectory of the frozen O06 preparation")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(inputs, output, args.method)


if __name__ == "__main__":
    main()
