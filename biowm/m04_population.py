"""Shared scoring and replay for the measured M04 population split."""

import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import write_json
from .interfaces import Prediction
from .m04_benchmark import FEATURES, SOURCE, VARIANT, adapter, case_metadata, checked_preparation
from .o02_benchmark import SEED, file_sha256
from .o10_benchmark import energy


MINUTES_PER_HOUR = 60
SCORED_CELLS = 128
REFERENCES = ("mean", "persistence")


def elapsed_hours(request):
    return (request.targets_at[0] - request.origin) / MINUTES_PER_HOUR


def standardize(train):
    origins = {label.independent_unit_id: req.observations[0].values for req, label in train}
    populations = np.concatenate([*origins.values(), *(label.value[0] for _, label in train)])
    scale = np.std(populations, axis=0, dtype=np.float64).astype(np.float32)
    if not np.isfinite(populations).all() or (populations < 0).any() or np.any(scale <= 0):
        raise ValueError("The fit needs nonnegative intensities and positive training scales")
    normalized = [(req.observations[0].values / scale, label.value[0] / scale, elapsed_hours(req))
                  for req, label in train]
    fit_mean = np.concatenate([target for _, target, _ in normalized]).mean(axis=0)
    return normalized, scale, fit_mean


def score(method, predict, model, example, scale, fit_mean, seed, device):
    request, target = example
    rng = np.random.default_rng(seed)
    initial = request.observations[0].values / scale
    n = SCORED_CELLS
    input_sample = initial[rng.choice(len(initial), n, replace=len(initial) < n)]
    with torch.inference_mode():
        sample = predict(model, input_sample, elapsed_hours(request), device).cpu()
    prediction = Prediction(request.example_id, "population", request.targets_at, FEATURES,
                            population_samples=(sample.numpy(),))
    prediction.validate_against(target)
    observed = target.value[0]
    selection = rng.choice(len(observed), min(len(observed), n), replace=False)
    truth = observed[selection] / scale
    predictions = {method: prediction.population_samples[0], "mean": np.broadcast_to(fit_mean, (n, len(FEATURES))),
                   "persistence": input_sample}
    if sample.shape != (n, len(FEATURES)) or any(not np.isfinite(values).all() for values in predictions.values()):
        raise ValueError(f"Invalid M04 population forecast {request.example_id}")
    return {name: energy(truth, points) for name, points in predictions.items()}, len(truth), sample


def macro(outcomes, methods):
    well_groups = defaultdict(list)
    for row in outcomes.values():
        well_groups[row["well"]].append(row["scores"])
    days = defaultdict(list)
    for well, results in well_groups.items():
        days[well.split("_", 1)[0]].append({method: mean(row[method] for row in results) for method in methods})
    return {method: mean(mean(row[method] for row in wells) for wells in days.values()) for method in methods}


def run(manifest, output, *, method, runtime, fit, predict, parameters, method_file):
    spec, _ = checked_preparation(manifest)
    device, lock = runtime()
    names = (Path(method_file), Path(__file__), Path(__file__).with_name("m04_benchmark.py"))
    sources = {path.name: file_sha256(path) for path in names}
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"method": method, **parameters,
               "benchmark_sha256": file_sha256(manifest.parent / "run-spec.json"), "sources": sources,
               "measurement": "fluorescence, no pretrained weights", "condition": "measured elapsed hours",
               "seed": SEED, "scale": "each channel's training standard deviation, zero origin",
               "predicted_cells": SCORED_CELLS, "maximum_truth_cells_per_query": SCORED_CELLS}, freeze=True)
    folds = {}
    for fold in sorted(spec["folds"]):
        train = list(adapter().examples(manifest, "A2", VARIANT, "train", fold=fold))
        ceilings = {role: [target["minute"] - origin["minute"] for _, origin, target in case_metadata(spec, fold, role)]
                    for role in ("train", "test")}
        if max(ceilings["train"]) >= min(ceilings["test"]):
            raise ValueError(f"M04 fold {fold} overlaps the training and scoring time ranges")
        seed = SEED + int(fold)
        normalized, scale, fit_mean = standardize(train)
        model, losses = fit(normalized, device, seed)
        pieces, predictions = {}, {}
        for index, example in enumerate(adapter().examples(manifest, "A2", VARIANT, "test", fold=fold)):
            request, target = example
            metric, n, sample = score(method, predict, model, example, scale, fit_mean, seed + index, device)
            predictions[request.example_id] = sample
            pieces[request.example_id] = {"well": target.independent_unit_id, "origin_minute": request.origin,
                                          "target_minute": request.targets_at[0], "scored_rows": n, "scores": metric}
        folds[fold] = macro(pieces, (method, *REFERENCES))
        write_json(output / f"{method}.fold-{fold}.metrics.json", {"fold": int(fold), "energy_distance": folds[fold],
                   "scale": scale.tolist(), "training_cases": len(train), "training_losses": losses,
                   "elapsed_minute_ranges": {role: [min(times), max(times)] for role, times in ceilings.items()},
                   "scored_queries": pieces})
        checkpoint = output / f"{method}.fold-{fold}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": model.cpu().state_dict(), "samples": predictions,
                    "scale": torch.from_numpy(scale.copy()), "method": method, "fold": int(fold)}, temporary)
        temporary.replace(checkpoint)
        print(f"{SOURCE} {method} fold {fold}: {len(pieces)} verified queries, {folds[fold]}", flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "A2", "variant": VARIANT,
                                        "method": method, "folds": folds})


def main(**settings):
    parser = argparse.ArgumentParser(description=settings["parameters"]["description"])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().parent != args.inputs.resolve():
        parser.error("Choose a run subdirectory inside the frozen experiment")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs.resolve() / "dataset.json", args.output, **settings)
