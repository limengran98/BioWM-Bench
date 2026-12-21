"""Fit State to unpaired population snapshots using observed collection times."""

import argparse
import fcntl
from importlib import metadata
import os
from pathlib import Path
import platform

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from . import o01_benchmark, o02_benchmark, o04_benchmark
from .o02_benchmark import GENE_COUNT, SCORED_CELLS, SEED, file_sha256, population_distance
from .o10_benchmark import LAYERS, METHOD, STATE_REVISION, WIDTH, make_state_model


CELL_SET = 32
BATCH = 8
STEPS = 192
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0005
MINUTES_PER_HOUR = 60
BENCHMARKS = {"O01": o01_benchmark, "O02": o02_benchmark, "O04": o04_benchmark}


def train_snapshot_pairs(train, times, seed, device, *, multiple_origins=False):
    rng = np.random.default_rng(seed)
    origin_rng = np.random.default_rng(np.random.SeedSequence([seed, 1])) if multiple_origins else None
    torch.manual_seed(seed)
    model = make_state_model(train[0].shape[1], CELL_SET, 1, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history = torch.from_numpy(np.stack(train)).to(device=device, dtype=torch.float32)
    elapsed = torch.tensor(times, device=device, dtype=torch.float32) / MINUTES_PER_HOUR
    losses = []
    counts = np.zeros((len(times), len(times)), dtype=np.int64)
    for _ in range(STEPS):
        targets = rng.integers(1, len(times), size=BATCH)
        pair = [np.stack([rng.choice(len(train[0]), CELL_SET, replace=False) for _ in targets])
                for _ in range(2)]
        target_index = torch.as_tensor(targets, device=device)
        past_cells = torch.as_tensor(pair[0], device=device)
        future = history[target_index[:, None], torch.as_tensor(pair[1], device=device)]
        if origin_rng is None:
            past = history[0, past_cells]
            intervals = elapsed[target_index]
            np.add.at(counts[0], targets, 1)
        else:
            origins = origin_rng.integers(0, targets)
            origin_index = torch.as_tensor(origins, device=device)
            past = history[origin_index[:, None], past_cells]
            intervals = elapsed[target_index] - elapsed[origin_index]
            np.add.at(counts, (origins, targets), 1)
        times_hours = intervals.reshape(-1, 1, 1)
        inputs = {"ctrl_cell_emb": past, "pert_emb": times_hours.expand(-1, CELL_SET, 1)}
        predicted = model(inputs).reshape_as(future)
        loss = model._compute_distribution_loss(predicted, future).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite State distribution loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return model, history, rng, losses, counts


def fit_snapshots(train, times, forecast_minute, seed, device, *, scored_cells=SCORED_CELLS):
    model, history, rng, losses, _ = train_snapshot_pairs(train, times, seed, device)
    query = rng.choice(len(train[0]), scored_cells, replace=False).reshape(-1, CELL_SET)
    visible = history[0, torch.as_tensor(query, device=device)]
    query_hours = visible.new_full((*visible.shape[:2], 1), forecast_minute / MINUTES_PER_HOUR)
    model.eval()
    with torch.inference_mode():
        estimate = model({"ctrl_cell_emb": visible, "pert_emb": query_hours}).reshape(scored_cells, -1).cpu().numpy()
    return estimate, model.cpu().state_dict(), losses


def runtime():
    import state

    if STATE_REVISION not in Path(state.__file__).parts:
        raise ValueError("Use the pinned State source revision")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    index = next((i for i in range(torch.cuda.device_count()) if "H100" in torch.cuda.get_device_name(i)), None)
    if index is None:
        raise RuntimeError("State requires a visible H100 for this run")
    torch.cuda.set_device(index)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    packages = ("arc-state", "torch", "numpy", "scipy", "geomloss", "transformers")
    return torch.device("cuda", index), {"python": platform.python_version(), "device": "cuda", "threads": 1,
        "packages": {name: metadata.version(name) for name in packages},
        "cuda": {"device_name": torch.cuda.get_device_name(index), "version": torch.version.cuda,
                 "allow_tf32": False, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]},
        "deterministic_algorithms": True}


def run(inputs, output):
    benchmark = inputs / "run-spec.json"
    frozen = read_document(benchmark)
    source = frozen["source"]
    spec = BENCHMARKS.get(source)
    if spec is None or (frozen["task"], frozen["variant"], frozen["time_unit"]) != ("A2", spec.VARIANT, "minute"):
        raise ValueError("An accepted A2 preparation with an observed collection clock is required")
    device, lock = runtime()
    fit_hashes = {str(minute): file_sha256(inputs / f"fold-{minute}.fit.npz") for minute in spec.FOLDS}
    contract = {"method": METHOD, "native_source_revision": STATE_REVISION,
                "benchmark_spec_sha256": file_sha256(benchmark), "frozen_fit_sha256": fit_hashes,
                "model": {"hidden_dim": WIDTH, "layers": LAYERS, "condition_width": 1, "cell_set": CELL_SET},
                "training": {"batch_size": BATCH, "steps": STEPS, "optimizer": "AdamW",
                             "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                             "loss": "State distribution loss", "seed_policy": "fixed seed plus target minute"},
                "condition": "elapsed hours since the observed zero-minute population",
                "sampling": "independent training cell sets without individual cell pairing"}
    write_json(output / "fit-spec.json", contract, freeze=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    folds = {}
    for minute, times in spec.FOLDS.items():
        if frozen["folds"][str(minute)]["train_minutes"] != list(times) or max(times) >= minute:
            raise ValueError(f"Population fold {minute} differs from the frozen clock")
        with np.load(inputs / f"fold-{minute}.fit.npz", allow_pickle=False) as archive:
            populations = [archive[f"t{time}"] for time in times]
        expected_shape = (frozen["fit_cells_per_time"], GENE_COUNT)
        if any(pop.shape != expected_shape or not np.isfinite(pop).all() for pop in populations):
            raise ValueError("Wrong training population shape or nonfinite measurements")
        seed = SEED + minute
        prediction, weights, losses = fit_snapshots(populations, times, minute, seed, device)
        checkpoint = output / f"{METHOD}.fold-{minute}.pt"
        staged = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": weights, "method": METHOD, "seed": seed, "target_minute": minute,
                    "prediction_sample": torch.from_numpy(prediction.copy())}, staged)
        staged.replace(checkpoint)
        with np.load(inputs / f"fold-{minute}.truth.npz", allow_pickle=False) as labels:
            truth = labels["expression"]
        scores = {METHOD: population_distance(truth, prediction)}
        write_json(output / f"{METHOD}.fold-{minute}.metrics.json", {"source": source, "target_minute": minute,
                   "energy_distance": scores, "scored_cells": len(truth), "training_losses": losses})
        folds[minute] = scores
        print(METHOD, source, minute, scores, flush=True)
    write_json(output / "summary.json", {"source": source, "task": "A2", "method": METHOD,
                                        "variant": spec.VARIANT, "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs, args.output)


if __name__ == "__main__":
    main()
