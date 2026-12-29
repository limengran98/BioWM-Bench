"""Evaluate continuous population dynamics on O03's held-out 18h snapshots."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from . import m04_mioflow, m04_scnode
from .bergen_benchmark import write_json
from .interfaces import Prediction
from .o02_benchmark import PCA_COMPONENTS, SEED, file_sha256
from .o03_benchmark import CONTEXT, HOURS, SOURCE, VARIANT, adapter, checked_fold
from .o03_state import SCORED_CELLS
from .o10_benchmark import energy


MODELS = {module.METHOD: module for module in (m04_scnode, m04_mioflow)}


def score(method, predict, test, guide_means, seed):
    rng = np.random.default_rng(seed)
    queries, predictions = {}, {}
    with torch.inference_mode():
        for request, measured in test:
            guide = request.background[CONTEXT]
            origin = request.observations[0].values
            visible = origin[rng.choice(len(origin), SCORED_CELLS, replace=len(origin) < SCORED_CELLS)]
            observed = measured.value[0]
            truth = observed[rng.choice(len(observed), min(len(observed), SCORED_CELLS), replace=False)]
            elapsed = request.targets_at[0] - request.origin
            sample = predict(visible, elapsed).cpu().clone()
            if not torch.isfinite(sample).all():
                raise ValueError(f"Nonfinite O03 {method} prediction for {guide}")
            Prediction(request.example_id, "population", request.targets_at, request.target_features,
                       population_samples=(sample.numpy(),)).validate_against(measured)
            values = {method: sample.numpy(), "mean": np.broadcast_to(guide_means[guide], visible.shape),
                      "persistence": visible}
            queries[guide] = {"held_out_library": measured.independent_unit_id, "origin_hour": request.origin,
                              "target_hour": request.targets_at[0], "available_input_cells": len(origin),
                              "available_truth_cells": len(observed), "scored_truth_cells": len(truth),
                              "predicted_cells": len(sample), "negative_output_entries": int((sample < 0).sum()),
                              "energy_distance": {name: energy(truth, population) for name, population in values.items()}}
            predictions[guide] = sample
    if queries.keys() != guide_means.keys():
        raise ValueError("O03 fit and held-out guide panels differ")
    return queries, predictions


def run(inputs, output, method):
    implementation = MODELS[method]
    device, lock = implementation.runtime()
    revision = m04_scnode.SCNODE_REVISION if implementation is m04_scnode else m04_mioflow.MIOFLOW_REVISION
    sources = (Path(__file__), Path(implementation.__file__), Path(__file__).with_name("o02_benchmark.py"))
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"method": method, "revision": revision,
               "benchmark_spec_sha256": file_sha256(inputs / "run-spec.json"),
               "source_code_sha256": {path.name: file_sha256(path) for path in sources},
               "pca_components": PCA_COMPONENTS if implementation is m04_mioflow else None,
               "fit_interval_hours": HOURS[1] - HOURS[0], "query_interval_hours": HOURS[2] - HOURS[0],
               "input": "expression and elapsed time; guide labels map pairs and evaluation groups",
               "training": "one shuffled dynamics pass over the 25 observed guide-specific population pairs",
               "scored_cell_budget": SCORED_CELLS, "seed": SEED,
               "reference_mean": "same guide group's training 12h feature mean"}, freeze=True)
    dataset = adapter()
    folds = {}
    for fold in (1, 2):
        manifest = inputs / f"fold-{fold}.json"
        spec, _, index, split = checked_fold(manifest)
        if (index, spec["origin_hour"], spec["fit_target_hour"], spec["query_target_hour"]) != (fold, *HOURS):
            raise ValueError("O03 differs from the measured train and query time grid")
        cases = list(dataset.examples(manifest, "A2", VARIANT, "train"))
        training = [(request.observations[0].values, measured.value[0], request.targets_at[0] - request.origin)
                    for request, measured in cases]
        guide_means = {request.background[CONTEXT]: measured.value[0].mean(axis=0) for request, measured in cases}
        if guide_means.keys() != set(spec["groups"]) or len(cases) != len(guide_means):
            raise ValueError("O03 fit requires each recorded guide group exactly once")
        seed = SEED + fold
        print(SOURCE, method, "fitting fold", fold, "on", device, flush=True)
        model, losses = implementation.fit(training, device, seed)
        test = dataset.examples(manifest, "A2", VARIANT, "test")
        queries, predictions = score(method, lambda visible, hours: implementation.predict(model, visible, hours, device),
                                     test, guide_means, seed)
        folds[fold] = {name: mean(row["energy_distance"][name] for row in queries.values())
                       for name in (method, "mean", "persistence")}
        write_json(output / f"{method}.fold-{fold}.metrics.json", {"fold": fold, "fit_replicate": split["fit_replicate"],
                   "query_replicate": split["query_replicate"], "energy_distance": folds[fold],
                   "training_loss": losses, "per_guide_target": queries})
        checkpoint = output / f"{method}.fold-{fold}.pt"
        pending = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": model.cpu().state_dict(), "predictions": predictions,
                    "selected_gene_ids": split["selected_gene_ids"], "groups": spec["groups"], "fold": fold}, pending)
        pending.replace(checkpoint)
        print(SOURCE, method, "fold", fold, len(queries), "held-out predictions", folds[fold], flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "A2", "variant": VARIANT,
                                        "method": method, "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=sorted(MODELS))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().parent != args.inputs.resolve():
        parser.error("Choose an output subdirectory of the frozen preparation")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs.resolve(), args.output.resolve(), args.method)


if __name__ == "__main__":
    main()
