"""Run native population models on the frozen O04 Timecourse holdouts."""

import argparse
import fcntl
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .bergen_benchmark import write_json
from .o02_benchmark import SEED, file_sha256, population_distance
from .o04_benchmark import (DAY, FIT_CELLS_PER_WELL, FOLDS, SCORED_CELLS_PER_WELL, SOURCE, VARIANT,
                            adapter, checked_fold)


def evaluate(implementation, method, train, times, features, target, seed, device):
    rng = np.random.default_rng(seed)
    if method == "B11":
        origin = 0
        # Each fit time contributes two complete wells. Reserve one well for CPA validation.
        validation = np.arange(len(train[0])) >= FIT_CELLS_PER_WELL
        snapshots = [(pop, time / DAY, validation) for pop, time in zip(train, times, strict=True)]
        model, losses = implementation.fit_snapshots(snapshots, features, device, seed)
    else:
        origin = times[-1]
        pairs = [(train[i], train[j], (times[j] - times[i]) / DAY)
                 for i, j in combinations(range(len(times)), 2)]
        model, losses = implementation.fit(pairs, device, seed)
    visible = train[times.index(origin)]
    wells = np.split(visible, 2, axis=0)
    start = np.concatenate([well[rng.choice(len(well), SCORED_CELLS_PER_WELL, replace=False)] for well in wells])
    with torch.inference_mode():
        estimate = implementation.predict(model, start, (target - origin) / DAY, device).cpu().clone()
    return estimate, model.cpu().state_dict(), losses, origin


def run(inputs, output, method):
    if method == "B09":
        from . import m04_scnode as implementation
    elif method == "B10":
        from . import m04_mioflow as implementation
    else:
        from . import population_cpa as implementation
    device, lock = implementation.runtime()
    files = (Path(__file__), Path(implementation.__file__), Path(__file__).with_name("o04_benchmark.py"))
    manifests = {minute: inputs / f"dataset-fold-{minute}.json" for minute in FOLDS}
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {
        "method": method, "seed": SEED,
        "benchmark_sha256": file_sha256(inputs / "run-spec.json"),
        "source_code_sha256": {path.name: file_sha256(path) for path in files},
        "descriptors_sha256": {minute: file_sha256(path) for minute, path in manifests.items()},
        "model_time_unit": "measured duration in days",
        "fit": ("Elapsed-dose CPA with entire training-well validation" if method == "B11"
                else "One shuffled pass over all ordered pairs of pre-target snapshots"),
        "initial_population": "day 0" if method == "B11" else "last pre-target day",
    }, freeze=True)
    dataset = adapter()
    folds = {}
    for target, descriptor in manifests.items():
        _, _, _, selection, _ = checked_fold(descriptor)
        times = selection["train_minutes"]
        fit = list(dataset.examples(descriptor, "A2", VARIANT, "train"))
        train = [fit[0][0].observations[0].values, *(truth.value[0] for _, truth in fit)]
        features = selection["selected_gene_ids"]
        seed = SEED + target
        samples, weights, losses, origin = evaluate(implementation, method, train, times, features, target, seed, device)
        (_, label), = dataset.examples(descriptor, "A2", VARIANT, "test")
        truth = label.value[0]
        rng = np.random.default_rng(seed)
        population_mean = np.broadcast_to(np.concatenate(train).mean(axis=0), truth.shape)
        persistence = np.concatenate([well[rng.choice(len(well), SCORED_CELLS_PER_WELL, replace=False)]
                                      for well in np.split(train[-1], 2, axis=0)])
        estimates = {method: samples.numpy(), "mean": population_mean, "persistence": persistence}
        folds[target] = {key: population_distance(truth, sample) for key, sample in estimates.items()}
        checkpoint = output / f"{method}.fold-{target}.pt"
        staged = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": weights, "prediction_sample": samples, "method": method,
                    "target_minute": target, "features": features}, staged)
        staged.replace(checkpoint)
        write_json(output / f"{method}.fold-{target}.metrics.json", {
            "target_minute": target, "initial_minute": origin, "energy_distance": folds[target],
            "negative_output_entries": int((samples < 0).sum()), "scored_wells": selection["test_well_labels"],
            "scored_cells": len(truth), "training_losses": losses,
        })
        print(SOURCE, method, target, folds[target], flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "A2", "variant": VARIANT,
                                        "method": method, "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("B09", "B10", "B11"), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().parent != args.inputs.resolve():
        parser.error("Choose a run subdirectory of the frozen preparation")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs, args.output, args.method)


if __name__ == "__main__":
    main()
