"""Compare frozen O04 and O06 CPA and State models against matched persistence."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from biowm import o04_benchmark, o06_benchmark
from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.o02_benchmark import SEED, file_sha256
from scripts.compare_a2_matched_origins import distance, make_predictor, original_indices, runtime


SOURCES = {"O04": o04_benchmark, "O06": o06_benchmark}
METHODS = ("B11", "B13")
PREPARATIONS = {"O04": "a2-timecourse-wells-v1", "O06": "a2-endpoint-pool-v1"}


def sampled_cells(population, count, seed, source):
    generator = np.random.default_rng(seed)
    if source == "O04":
        return np.concatenate([well[generator.choice(len(well), count // 2, replace=False)]
                               for well in np.split(population, 2)])
    return population[generator.choice(len(population), count, replace=False)]


@torch.inference_mode()
def compare_fold(inputs, source, method, target, draws, device):
    preparation = SOURCES[source]
    descriptor = inputs / f"dataset-fold-{target}.json"
    dataset = preparation.adapter()
    fit = list(dataset.examples(descriptor, "A2", preparation.VARIANT, "train"))
    (_, observed), = dataset.examples(descriptor, "A2", preparation.VARIANT, "test")
    truth = torch.as_tensor(observed.value[0], device=device, dtype=torch.float64)
    train = [fit[0][0].observations[0].values, *(label.value[0] for _, label in fit)]
    minutes = [0, *(int(label.targets_at[0]) for _, label in fit)]
    if tuple(minutes) != tuple(preparation.FOLDS[target]) or minutes[-1] >= target:
        raise ValueError(f"Population clock differs from the frozen {source} fold {target}")

    run = f"{method}-{'time-' if source == 'O04' else ''}h100"
    checkpoint = inputs / run / f"{method}.fold-{target}.pt"
    replay = inputs / f"{run}-replay" / checkpoint.name
    if not equal_checkpoint(checkpoint, replay):
        raise ValueError(f"Archived {source} {method} checkpoint disagrees with its independent run")
    archive = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (archive["method"], archive["target_minute"]) != (method, target):
        raise ValueError(f"Wrong archive for {source} {method} fold {target}")

    divisor = 1440 if source == "O04" and method == "B11" else 60
    predictor = make_predictor(method, truth.shape[1], archive["state_dict"], device)
    truth_within = torch.cdist(truth, truth, compute_mode="donot_use_mm_for_euclid_dist").mean()

    def forecast(visible, minute, seed):
        clock = torch.tensor((minute / divisor, target / divisor), dtype=torch.float32, device=device)
        return predictor(torch.as_tensor(visible, dtype=torch.float32, device=device), clock, seed)

    seed = SEED + target
    if method == "B13":
        indices = original_indices(method, seed, minutes, len(train[0]), len(truth))
        original = train[0][indices]
    else:
        original = sampled_cells(train[0], len(truth), seed, source)
    np.testing.assert_allclose(forecast(original, 0, seed).cpu().numpy(), archive["prediction_sample"].numpy(),
                               rtol=4e-4, atol=3e-4)
    canonical = read_document(inputs / run / f"{method}.fold-{target}.metrics.json")["energy_distance"][method]
    np.testing.assert_allclose(distance(truth, archive["prediction_sample"].to(device), truth_within),
                               canonical, rtol=1e-8, atol=1e-9)

    rows = []
    for anchor, minute, population in (("first", minutes[0], train[0]), ("latest", minutes[-1], train[-1])):
        for draw in range(draws):
            draw_seed = seed + draw
            visible = sampled_cells(population, len(truth), draw_seed, source)
            prediction = forecast(visible, minute, draw_seed)
            rows.append({"anchor": anchor, "anchor_minute": minute, "seed": draw_seed,
                         "model": distance(truth, prediction, truth_within),
                         "persistence": distance(truth, torch.as_tensor(visible, device=device), truth_within)})
    return {"target_minute": target, "scored_cells": len(truth), "draws": rows,
            "archive_checkpoint_sha256": file_sha256(checkpoint),
            "anchor_means": {anchor: {metric: mean(row[metric] for row in rows if row["anchor"] == anchor)
                                      for metric in ("model", "persistence")} for anchor in ("first", "latest")}}


def run(runs, output, method, draws):
    device, lock = runtime(method)
    inputs = {source: runs / source / name for source, name in PREPARATIONS.items()}
    helper = Path(__file__).with_name("compare_a2_matched_origins.py")
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "run-spec.json", {
        "task": "A2", "method": method, "draws_per_fold": draws,
        "protocol_hashes": {source: file_sha256(path / "run-spec.json") for source, path in inputs.items()},
        "source_code_sha256": {path.name: file_sha256(path) for path in (Path(__file__), helper)},
        "sampling": {"O04": "128 cells per training well", "O06": "256 cells from the observed population"},
        "comparison": "Frozen weights and identical input cells for the model and persistence",
    }, freeze=True)
    results = {}
    for source, path in inputs.items():
        folds = results[source] = {}
        for target in SOURCES[source].FOLDS:
            metrics_file = output / f"{source}.fold-{target}.metrics.json"
            result = compare_fold(path, source, method, target, draws, device)
            folds[target] = result
            write_json(metrics_file, result, freeze=True)
            print(source, method, target, result["anchor_means"], flush=True)
    write_json(output / "summary.json", {"method": method, "sources": results}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--draws", type=int, default=32)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.draws < 1 or output.is_relative_to(args.runs.resolve()):
        parser.error("Use a positive draw count and an output outside the indexed runs")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.runs, output, args.method, args.draws)


if __name__ == "__main__":
    main()
