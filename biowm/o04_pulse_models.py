"""Score O04 Pulse zero-shot transfer and independent target-well support."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from .bergen_benchmark import write_json
from .metrics import budget_auc
from .o02_benchmark import SEED, file_sha256, population_distance
from .o04_pulse import BUDGETS, CELLS, DAY, FOLDS, SOURCE, VARIANT, checked_fold, load_arrays


def fit_and_predict(backend, method, manifest, detail, training, device):
    heldout = detail["heldout_days"]
    seed = SEED + heldout
    durations = sorted({detail["days_by_well"][well] for well in training})
    by_duration = {day: np.concatenate([values for well, values in training.items()
                                       if detail["days_by_well"][well] == day])
                   for day in durations}
    if method == "B13":
        sample, weights, losses = backend.fit_snapshots(
            list(by_duration.values()), [day * DAY for day in durations], heldout * DAY, seed, device,
            scored_cells=CELLS,
        )
        return sample, weights, losses

    validation = load_arrays(manifest, "validation")
    snapshots = [(matrix, detail["days_by_well"][well], np.full(len(matrix), is_validation, dtype=bool))
                 for is_validation, wells in ((False, training), (True, validation))
                 for well, matrix in wells.items()]
    model, losses = backend.fit_snapshots(snapshots, detail["features"], device, seed)
    rng = np.random.default_rng(seed)
    controls = np.concatenate([values[rng.choice(len(values), CELLS // 2, replace=False)]
                               for well, values in training.items() if detail["days_by_well"][well] == 0])
    with torch.inference_mode():
        sample = backend.predict(model, controls, heldout, device).cpu().numpy()
    return sample, model.cpu().state_dict(), losses


def scores_for_query(estimate, query_well, revealed, measurements):
    target = measurements[query_well]
    if len(revealed) != BUDGETS[-1] or len(set(revealed)) != len(revealed) or query_well in revealed:
        raise ValueError("Each Pulse query requires two unique non-query support wells")
    base_mean = estimate.mean(axis=0)
    curve = []
    for budget in BUDGETS:
        support = revealed[:budget]
        shift = np.mean([measurements[well].mean(axis=0) - base_mean for well in support], axis=0) if support else 0.0
        calibrated = np.maximum(estimate + shift, 0.0)
        error = population_distance(target, calibrated)
        curve.append({"budget": budget, "revealed_wells": support, "energy_distance": error})
    initial = curve[0]["energy_distance"]
    auc = budget_auc([(row["budget"], row["energy_distance"]) for row in curve], max_budget=BUDGETS[-1])
    return {"zero_shot": initial, "budget_auc": auc, "curve": curve,
            "gain_at_full_budget": initial - curve[-1]["energy_distance"]}


def run(inputs, output, method):
    if method == "B11":
        from . import population_cpa as backend

        settings = {**backend.parameters(), "dose_unit": "days of exposure",
                    "validation": "C well at every seen duration"}
    else:
        from . import population_state as backend
        from .o10_benchmark import LAYERS, STATE_REVISION, WIDTH

        settings = {"upstream_revision": STATE_REVISION, "condition_unit": "hours of exposure",
                    "width": WIDTH, "layers": LAYERS, "steps": backend.STEPS, "batch": backend.BATCH,
                    "lr": backend.LEARNING_RATE, "weight_decay": backend.WEIGHT_DECAY,
                    "cell_set": backend.CELL_SET, "training": "native State distribution loss on A/B well samples"}
    device, lock = backend.runtime()
    descriptors = {day: inputs / f"dataset-fold-{day}.json" for day in FOLDS}
    sources = (Path(__file__), Path(backend.__file__), Path(__file__).with_name("o04_pulse.py"))
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {
        "method": method, "seed": SEED, "settings": settings,
        "support_update": "equal-weight revealed-well mean residual, clipped to nonnegative expression",
        "source_code_sha256": {path.name: file_sha256(path) for path in sources},
        "benchmark_sha256": file_sha256(inputs / "run-spec.json"),
        "descriptors_sha256": {day: file_sha256(path) for day, path in descriptors.items()},
    }, freeze=True)
    folds = {}
    for day, descriptor in descriptors.items():
        _, _, _, detail, _ = checked_fold(descriptor)
        training = load_arrays(descriptor, "fit")
        if day != detail["heldout_days"] or any(detail["days_by_well"][well] == day for well in training):
            raise ValueError("O04 target duration leaks into fitting")
        sample, weights, losses = fit_and_predict(backend, method, descriptor, detail, training, device)
        measured = load_arrays(descriptor, "withheld")
        training_mean = np.concatenate([values for well, values in training.items() if detail["days_by_well"][well] > 0]
                                       ).mean(axis=0)
        estimates = {method: sample, "mean": np.broadcast_to(training_mean, sample.shape)}
        scores = {well: {name: scores_for_query(estimate, well, support, measured)
                         for name, estimate in estimates.items()}
                  for well, support in detail["support_by_query"].items()}
        folds[day] = {name: float(np.mean([query[name]["budget_auc"] for query in scores.values()]))
                      for name in estimates}
        write_json(output / f"{method}.fold-{day}.metrics.json", {
            "heldout_days": day, "scope": detail["group_scope"], "budget_auc": folds[day],
            "training_losses": losses, "queries": scores, "negative_output_entries": int((sample < 0).sum()),
        })
        checkpoint = output / f"{method}.fold-{day}.pt"
        staged = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": weights, "prediction": torch.from_numpy(sample.copy()), "heldout_days": day,
                    "features": detail["features"], "method": method}, staged)
        staged.replace(checkpoint)
        print(SOURCE, "Pulse", method, day, folds[day], flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "B", "variant": VARIANT,
                                         "method": method, "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("B11", "B13"))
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
