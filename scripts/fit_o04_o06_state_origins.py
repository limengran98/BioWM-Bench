"""Fit State with multiple pre-target origins on frozen O04 and O06 folds."""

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
from scripts.compare_o04_o06_a2_origins import PREPARATIONS, SOURCES, sampled_cells
from scripts.verify_forecast_information import verified_summary


SCORES = ("persistence", "state_first_origin_fit", "state_multi_origin_fit")


@torch.inference_mode()
def score_latest(model, population, truth, minute, target, source, reference, device):
    truth = torch.as_tensor(truth, dtype=torch.float64, device=device)
    within = torch.cdist(truth, truth, compute_mode="donot_use_mm_for_euclid_dist").mean()
    hours = (target - minute) / state.MINUTES_PER_HOUR
    expected = [draw for draw in reference["draws"] if draw["anchor"] == "latest"]
    if [draw["seed"] for draw in expected] != [SEED + target + i for i in range(32)]:
        raise ValueError(f"Expected the 32 matched-origin draws for {source} {target}")
    scores = []
    for draw in expected:
        if draw["anchor_minute"] != minute:
            raise ValueError(f"Latest visible snapshot differs in {source} {target}")
        sample = sampled_cells(population, len(truth), draw["seed"], source)
        visible = torch.as_tensor(sample, dtype=torch.float32, device=device)
        cells = visible.reshape(-1, state.CELL_SET, visible.shape[1])
        elapsed = cells.new_full(cells.shape[:2] + (1,), hours)
        prediction = model({"ctrl_cell_emb": cells, "pert_emb": elapsed}).reshape_as(visible)
        baseline = distance(truth, visible, within)
        if not isclose(baseline, draw["persistence"], rel_tol=1e-10, abs_tol=1e-11):
            raise ValueError(f"Persistence score differs from the paired draw for {source} {target}")
        scores.append({"seed": draw["seed"], "persistence": baseline, "state_first_origin_fit": draw["model"],
                       "state_multi_origin_fit": distance(truth, prediction, within)})
    return scores


def fit_fold(inputs, source, target, reference, device):
    preparation = SOURCES[source]
    descriptor = inputs / f"dataset-fold-{target}.json"
    dataset = preparation.adapter()
    cases = list(dataset.examples(descriptor, "A2", preparation.VARIANT, "train"))
    (_, observed), = dataset.examples(descriptor, "A2", preparation.VARIANT, "test")
    times = list(preparation.FOLDS[target])
    if [0, *(int(label.targets_at[0]) for _, label in cases)] != times or times[-1] >= target:
        raise ValueError(f"Forecast clock differs from the frozen {source} fold {target}")
    snapshots = [cases[0][0].observations[0].values, *(label.value[0] for _, label in cases)]
    print(source, target, "fitting State with", len(times) - 1, "available training origins", flush=True)
    model, _, _, losses, counts = state.train_snapshot_pairs(snapshots, times, SEED + target, device,
                                                             multiple_origins=True)
    pairs = [{"origin_minute": start, "target_minute": end, "sampled_sets": int(counts[i, j])}
             for i, start in enumerate(times) for j, end in enumerate(times) if i < j]
    draws = score_latest(model.eval(), snapshots[-1], observed.value[0], times[-1], target, source, reference, device)
    weights = model.cpu().state_dict()
    if len(times) == 2:
        frozen_run = inputs / "B13-h100" / f"B13.fold-{target}.pt"
        original = torch.load(frozen_run, map_location="cpu", weights_only=True)["state_dict"]
        if (weights.keys() != original.keys() or any(not torch.equal(weights[k], original[k]) for k in weights)
                or any(draw["state_first_origin_fit"] != draw["state_multi_origin_fit"] for draw in draws)):
            raise ValueError(f"Single-available-origin control differs in {source} {target}")
    return {"target_minute": target, "anchor_minute": times[-1], "training_pairs": pairs, "training_losses": losses,
            "draws": draws, "mean_energy_distance": {key: mean(row[key] for row in draws) for key in SCORES}}, weights


def run(runs, reference_dir, output):
    reference = verified_summary(reference_dir)
    if reference["method"] != state.METHOD or set(reference["sources"]) != set(SOURCES):
        raise ValueError("Use the independently replayed O04/O06 State matched-origin reference")
    device, lock = state.runtime()
    inputs = {source: runs / source / name for source, name in PREPARATIONS.items()}
    protocols = {source: file_sha256(path / "run-spec.json") for source, path in inputs.items()}
    if read_document(reference_dir / "primary/run-spec.json")["protocol_hashes"] != protocols:
        raise ValueError("Matched-origin reference was scored on another frozen preparation")
    write_json(output / "runtime-lock.json", lock, freeze=True)
    files = (Path(__file__), Path(state.__file__), Path(__file__).with_name("compare_o04_o06_a2_origins.py"))
    write_json(output / "run-spec.json", {
        "task": "A2", "method": state.METHOD, "inputs": protocols,
        "reference_sha256": file_sha256(reference_dir / "primary/summary.json"),
        "source_code_sha256": {path.name: file_sha256(path) for path in files},
        "training": {"steps": state.STEPS, "batch_size": state.BATCH, "cell_set": state.CELL_SET,
                     "learning_rate": state.LEARNING_RATE, "weight_decay": state.WEIGHT_DECAY,
                     "seed_plus_target_minute": SEED,
                     "sampling": "same training targets and cell-index draws, uniform earlier start per target"},
        "forecast": "same latest visible snapshot, sampled cells and holdouts as the matched-origin reference",
    }, freeze=True)
    results = {}
    for source, directory in inputs.items():
        folds = results[source] = {}
        for target in SOURCES[source].FOLDS:
            metrics = output / f"{source}.fold-{target}.metrics.json"
            checkpoint = output / f"{source}.fold-{target}.pt"
            if metrics.is_file() and checkpoint.is_file():
                folds[target] = read_document(metrics)
                continue
            fold, weights = fit_fold(directory, source, target, reference["sources"][source][str(target)], device)
            temporary = checkpoint.with_suffix(".pt.tmp")
            torch.save({"state_dict": weights, "method": state.METHOD, "target_minute": target}, temporary)
            temporary.replace(checkpoint)
            write_json(metrics, fold, freeze=True)
            folds[target] = fold
            print(source, target, fold["mean_energy_distance"], flush=True)
    write_json(output / "summary.json", {"method": state.METHOD, "sources": results}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(args.runs.resolve()) or output.is_relative_to(args.reference.resolve()):
        parser.error("Choose an output outside the indexed runs and matched-origin reference")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.runs, args.reference, output)


if __name__ == "__main__":
    main()
