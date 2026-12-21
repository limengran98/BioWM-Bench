"""Score S02's five-frame reveal with common B08 draws and frozen A1 weights."""

import argparse
import fcntl
from importlib import metadata
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from . import s02_benchmark as source, s02_observation_update as a4
from .bergen_benchmark import EPOCHS, SEED, write_json
from .evidence import read_document
from .prefix_models import BATCH_SIZE, runtime_lock
from .registry import Registry
from .s02_a4_followup import check_comparator, reference
from .s02_models import load_frozen
from .trajectory_models import ForecastWindow


METHOD = "B08"
FOLDS = ("1", "2", "3", "4", "5")


def restore_scoring_rng(model, train, center, scale, seed, device):
    """Advance the A1 draw streams past batches that carried a training target."""
    available = []
    for field in train:
        _, labels = source.field_windows(field, center, scale)
        available.append(np.isfinite(labels).any(axis=-1).reshape(-1))
    valid = torch.as_tensor(np.concatenate(available), device=device)
    shuffle = torch.Generator(device=device).manual_seed(seed)
    full, tail = divmod(len(valid), BATCH_SIZE)
    # Empty batches were skipped by the A1 optimizer and consumed no forecast draws.
    full_draws = tail_draws = 0
    for _ in range(EPOCHS):
        selected = valid[torch.randperm(len(valid), generator=shuffle, device=device)]
        full_draws += int(selected[:full * BATCH_SIZE].reshape(full, BATCH_SIZE).any(dim=1).sum())
        if tail:
            tail_draws += int(selected[full * BATCH_SIZE:].any())
    generator = torch.cuda.default_generators[device.index]
    original = generator.get_offset()
    offset = original
    for size, calls in ((BATCH_SIZE, full_draws), (tail, tail_draws)):
        if calls:
            before = generator.get_offset()
            torch.randn((size, model.samples, model.recognition.hidden_size), device=device, dtype=torch.float32)
            offset += calls * (generator.get_offset() - before)
    generator.set_offset(offset)
    # Pinned torchsde uses one NumPy seed per forecast interval for Brownian noise.
    np.random.randint(0, 2 ** 31 - 1, size=(full_draws + tail_draws) * source.HORIZON)
    return {"training_windows": len(valid), "training_batches_with_targets": full_draws + tail_draws}


def common_draws(model, hidden, visible, device):
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index]):
            before = model(hidden)["point"]
    finally:
        np.random.set_state(numpy_state)
    return before, model(visible)["point"]


@torch.inference_mode()
def score_field(field, model, center, scale, device):
    window, values = source.field_windows(field, center, scale)
    truth = torch.as_tensor(values, device=device)
    targets = truth.reshape(-1, source.HORIZON, 1)
    clock = window.times.to(device)
    errors = {name: [] for name in ("model.frozen", "model.updated", "persistence.frozen", "persistence.updated")}
    revealed = 0
    for offset in range(0, len(targets), BATCH_SIZE):
        part = slice(offset, offset + BATCH_SIZE)
        visible = ForecastWindow(window.observations[part].to(device), window.observed[part].to(device),
                                 window.actions[part].to(device), clock)
        hidden = a4.frozen_view(visible)
        before, after = common_draws(model, hidden, visible, device)
        expected = targets[part]
        valid = expected.isfinite()
        revealed += int((valid.any(dim=1) & visible.observed[:, -a4.REVEAL_MINUTES:].any(dim=1)).sum())
        for name, prediction in zip(errors, (before, after, a4.carry(hidden, source.HORIZON),
                                              a4.carry(visible, source.HORIZON)), strict=True):
            if prediction.shape != expected.shape or not prediction.isfinite().all():
                raise ValueError(f"Invalid S02 A4 {name} forecast on {field.file_id}")
            errors[name].append(torch.where(valid, (prediction - expected).abs(), 0).double())
    valid = truth.isfinite()
    nmae = {name: a4.field_nmae(torch.cat(batches).reshape_as(truth), valid) for name, batches in errors.items()}
    return {"scores": {name: a4.paired(nmae[f"{name}.frozen"], nmae[f"{name}.updated"])
                       for name in ("model", "persistence")},
            "scored_timepoints": int(valid.sum()), "scored_windows": int(valid.any(dim=-1).sum()),
            "observed_update_windows": revealed, "valid_cells": int(valid.any(dim=(0, 2)).sum())}


def score_fold(run, plan, fields, fold, device, registry):
    assignment = plan["splits"][fold]
    train = [field for field in fields if assignment[field.file_id] == "train"]
    center, scale = source.fit_scale(train)
    weights = torch.load(run / f"{METHOD}.fold-{fold}.pt", map_location="cpu", weights_only=True)
    if (weights["method"], weights["fold"], weights["feature_center"], weights["feature_scale"]) != (
            METHOD, int(fold), center, scale):
        raise ValueError(f"S02 B08 fold {fold} checkpoint normalization differs")
    seed = SEED + int(fold)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = registry.initialize_trajectory(METHOD, observations=1, actions=1, outputs=1).to(device).eval()
    model.load_state_dict(weights["state_dict"])
    rng = restore_scoring_rng(model, train, center, scale, seed, device)
    original = read_document(run / f"{METHOD}.fold-{fold}.metrics.json")["field_scores"]
    scores = {}
    for field in (field for field in fields if assignment[field.file_id] == "test"):
        row = score_field(field, model, center, scale, device)
        measured, expected = row["scores"]["model"]["updated"], original[field.file_id]
        if (not isclose(measured, expected["nmae"], rel_tol=1e-6, abs_tol=1e-8)
                or any(row[key] != expected[key] for key in ("scored_windows", "scored_timepoints", "valid_cells"))):
            raise ValueError(f"S02 B08 revealed score differs from A1 on {field.file_id}: {measured} vs {expected['nmae']}")
        scores[field.file_id] = row
        print(f"S02 B08 A4 fold {fold} field {field.file_id}: revealed score matches A1", flush=True)
    metrics = {name: a4.paired(*(mean(row["scores"][name][view] for row in scores.values())
                                for view in ("frozen", "updated"))) for name in ("model", "persistence")}
    return {"fold": int(fold), "fold_update_gain": {METHOD: metrics["model"]["update_gain"]},
            "scores": metrics, "fields": scores, "rng": {"seed": seed, **rng},
            "scored_windows": sum(row["scored_windows"] for row in scores.values()),
            "observed_update_windows": sum(row["observed_update_windows"] for row in scores.values())}


def run(payload, lane, fold):
    batch = payload / "pilot-runs/S02/a4-b08-matched-noise-v1"
    batch.mkdir(parents=True, exist_ok=True)
    with (batch / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline, fitted, replay = a4.paths(payload, METHOD)
        plan, fields = load_frozen(baseline, payload / "data/manifests/S02.json", 4)
        matched = reference(payload, batch, baseline, plan["splits"])
        a4.freeze(batch, METHOD, plan, baseline, fitted, replay)
        fit = read_document(fitted / "run-spec.json")
        registry = Registry.load()
        binding = registry.method_runtimes["methods"][METHOD]
        if ((fit["training"]["seed"], fit["training"]["epochs"], fit["training"]["batch_size"]) != (SEED, EPOCHS, BATCH_SIZE)
                or (binding["settings"], binding["revision"]) != (fit["settings"], fit["method_revision"])
                or any(source.digest(Path(__file__).with_name(name)) != digest
                       for name, digest in fit["source_code_sha256"].items())):
            raise ValueError("S02 B08 requires the original A1 training protocol")
        device, lock = runtime_lock(METHOD, "cuda")
        lock["packages"]["pandas"] = metadata.version("pandas")
        if lock != read_document(fitted / "runtime-lock.json"):
            raise ValueError("S02 B08 paired scoring requires the pinned H100 environment")
        write_json(batch / "scoring-lock.json", {"scorer_sha256": source.digest(Path(__file__)),
                   "a1_fit_spec_sha256": source.digest(fitted / "run-spec.json"),
                   "reference_lock_sha256": source.digest(batch / "reference-lock.json")}, freeze=True)
        for name, weights in zip(a4.LANES, (fitted, replay), strict=True):
            if lane is not None and lane != name:
                continue
            output = batch / name
            output.mkdir(exist_ok=True)
            write_json(output / "runtime-lock.json", lock, freeze=True)
            for label in (fold,) if fold else FOLDS:
                path = output / f"fold-{label}.metrics.json"
                print(f"S02 B08 A4 {name} fold {label}: testing common draws on H100", flush=True)
                result = (read_document(path) if path.is_file()
                          else score_fold(weights, plan, fields, label, device, registry))
                check_comparator(result, matched[label], METHOD, label)
                write_json(path, result, freeze=True)
                print(f"S02 B08 A4 {name} fold {label}: {result['scores']}", flush=True)
            completed = {label: output / f"fold-{label}.metrics.json" for label in FOLDS}
            if all(path.is_file() for path in completed.values()):
                write_json(output / "summary.json", {"source": "S02", "task": "A4", "variant": a4.VARIANT,
                           "methods": [METHOD], "folds": {label: read_document(path)["fold_update_gain"]
                                                         for label, path in completed.items()}}, freeze=True)
        if all((batch / name / "summary.json").is_file() for name in a4.LANES):
            a4.verified_method(batch, METHOD)
            print("S02 B08 A4: primary and independent replay match across all five folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--lane", choices=a4.LANES)
    parser.add_argument("--fold", choices=FOLDS)
    args = parser.parse_args()
    run(args.payload.resolve(), args.lane, args.fold)


if __name__ == "__main__":
    main()
