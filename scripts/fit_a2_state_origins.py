"""Fit State from multiple measured starts and score the same latest-snapshot queries."""

import argparse
import fcntl
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from biowm import population_state as state
from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.o02_benchmark import SEED, file_sha256
from scripts.compare_a2_matched_origins import distance
from scripts.compare_a2_snapshot_anchors import INPUTS, load_populations


@torch.inference_mode()
def score_latest(model, visible_population, truth, start, target, reference, device):
    y = torch.as_tensor(truth, device=device, dtype=torch.float64)
    x = torch.as_tensor(visible_population, device=device, dtype=torch.float32)
    within = torch.cdist(y, y, compute_mode="donot_use_mm_for_euclid_dist").mean()
    elapsed = np.float32(target / state.MINUTES_PER_HOUR) - np.float32(start / state.MINUTES_PER_HOUR)
    results = []
    for draw in reference["draws"]:
        if draw["anchor"] != "latest":
            continue
        if draw["anchor_minute"] != start:
            raise ValueError("The paired State forecasts require the same latest snapshot")
        indices = np.random.default_rng(draw["seed"]).choice(len(x), len(y), replace=False)
        visible = x[torch.as_tensor(indices, device=device)]
        cells = visible.reshape(-1, state.CELL_SET, x.shape[1])
        hours = cells.new_full((*cells.shape[:2], 1), float(elapsed))
        forecast = model({"ctrl_cell_emb": cells, "pert_emb": hours}).reshape_as(visible)
        persistence = distance(y, visible, within)
        if not isclose(persistence, draw["persistence"], rel_tol=1e-10, abs_tol=1e-11):
            raise ValueError("The persistence score differs from the prior matched-origin draw")
        results.append({"seed": draw["seed"], "persistence": persistence, "state_first_origin_fit": draw["model"],
                        "state_multi_origin_fit": distance(y, forecast, within)})
    if len(results) != 32:
        raise ValueError("Expected the 32 draws from the corresponding matched-origin fold")
    return results


def run(runs, reference_path, output):
    reference = read_document(reference_path)
    if reference["method"] != state.METHOD or set(reference["sources"]) != set(INPUTS):
        raise ValueError("Use the verified short-horizon State comparison as the reference")
    device, lock = state.runtime()
    inputs = {source: runs / source / variant for source, variant in INPUTS.items()}
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "run-spec.json", {
        "task": "A2", "method": state.METHOD,
        "inputs": {source: file_sha256(path / "run-spec.json") for source, path in inputs.items()},
        "reference_sha256": file_sha256(reference_path),
        "code_sha256": {Path(__file__).name: file_sha256(Path(__file__)),
                        "population_state.py": file_sha256(Path(state.__file__))},
        "training": {"steps": state.STEPS, "batch_size": state.BATCH, "cell_set": state.CELL_SET,
                     "optimizer": "AdamW", "learning_rate": state.LEARNING_RATE, "weight_decay": state.WEIGHT_DECAY,
                     "seed_plus_target_minute": SEED, "condition": "hours from the visible origin to the target",
                     "sampling": "same training target and cell-index draws; uniform among earlier origins per target"},
        "inference": "latest visible snapshot, same scored cells, target and 32 draws as the existing State comparison",
    }, freeze=True)
    sources = {}
    for source, directory in inputs.items():
        spec = read_document(directory / "run-spec.json")
        if (spec["source"], spec["task"], spec["time_unit"]) != (source, "A2", "minute"):
            raise ValueError("Expected a frozen A2 minute-clock preparation")
        folds = sources[source] = {}
        for label, fixed in spec["folds"].items():
            target = int(label)
            times = fixed["train_minutes"]
            if len(times) < 3 or times != sorted(set(times)) or times[-1] >= target:
                raise ValueError("Multiple training origins require ordered, pre-target times")
            old = reference["sources"][source][label]
            descriptor = read_document(directory / f"dataset-fold-{label}.json")
            x = load_populations(directory / f"fold-{label}.fit.npz", descriptor, [f"t{time}" for time in times])
            y, = load_populations(directory / f"fold-{label}.truth.npz", descriptor, ["expression"])
            print(source, target, "training State on", len(times) * (len(times) - 1) // 2, "ordered snapshot pairs", flush=True)
            model, _, _, losses, counts = state.train_snapshot_pairs(x, times, SEED + target, device, multiple_origins=True)
            scores = score_latest(model.eval(), x[-1], y, times[-1], target, old, device)
            columns = ("persistence", "state_first_origin_fit", "state_multi_origin_fit")
            fold = {"target_minute": target, "anchor_minute": times[-1], "scored_cells": len(y),
                    "training_pairs": [{"origin_minute": start, "target_minute": end, "sampled_sets": int(counts[i, j])}
                                       for i, start in enumerate(times) for j, end in enumerate(times) if i < j],
                    "training_losses": losses, "draws": scores,
                    "mean_energy_distance": {column: mean(row[column] for row in scores) for column in columns}}
            folds[label] = fold
            checkpoint = output / f"{source}.fold-{label}.pt"
            staged = checkpoint.with_suffix(".pt.tmp")
            torch.save({"state_dict": model.cpu().state_dict(), "method": state.METHOD, "target_minute": target}, staged)
            staged.replace(checkpoint)
            write_json(output / f"{source}.fold-{label}.metrics.json", fold)
            print(source, target, fold["mean_energy_distance"], flush=True)
    write_json(output / "summary.json", {"method": state.METHOD, "sources": sources})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(args.runs.resolve()):
        parser.error("Choose an output directory outside the indexed runs")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.runs.resolve(), args.reference.resolve(), output)


if __name__ == "__main__":
    main()
