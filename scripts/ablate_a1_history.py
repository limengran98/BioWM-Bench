"""Compare B03 input availability on frozen, replicate-held-out A1 folds."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from biowm import s02_benchmark, s02_models
from biowm.bergen_benchmark import EPOCHS, SEED, STEP_SIZE, train_windows, write_json
from biowm.evidence import read_document
from biowm.prefix_forecast import HISTORY, HORIZON, forecast_window, normalization
from biowm.prefix_models import BATCH_SIZE, load_frozen, runtime_lock, train_data
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.trajectory_models import ForecastWindow


BASELINES = {"S02": "a1-binary", "S04": "a1-optofgfr", "M05": "a1-figure1e"}
PEAK_PROMINENCE = 0.25


def visible(window, arm):
    observations, observed, actions = window.observations, window.observed, window.actions
    if arm in ("last_frame", "last_frame_and_schedule"):
        observed = observed.clone()
        observed[:, :-1] = False
        observations = torch.where(observed, observations, 0)
    if arm not in ("history_and_schedule", "last_frame_and_schedule"):
        actions = torch.zeros_like(actions)
    return ForecastWindow(observations, observed, actions, window.times)


def batches(group, center, scale, frame, scheduled):
    if scheduled:
        history, truth = s02_benchmark.field_windows(group, center, scale)
        for i, targets in enumerate(truth):
            ids = np.arange(len(group.cells))
            batch = slice(i * len(ids), (i + 1) * len(ids))
            window = ForecastWindow(history.observations[batch], history.observed[batch],
                                    history.actions[batch], history.times)
            yield ids, window, torch.as_tensor(targets[:, :, None])
    else:
        for start in group.starts:
            ids = np.flatnonzero(group.eligible(start))
            if ids.size:
                values = group.values[ids, start:start + HISTORY + HORIZON]
                scaled = torch.as_tensor(((values - center) / scale).astype(np.float32))
                yield ids, forecast_window(scaled, frame), scaled[:, HISTORY:]


def peak_error(truth, point, frame):
    top, timing = truth.max(dim=1)
    unique = (truth == top[:, None]).sum(dim=1) == 1
    edge = torch.maximum(truth[:, 0], truth[:, -1])
    eligible = truth.isfinite().all(dim=1) & unique & (top - edge >= PEAK_PROMINENCE)
    error = (point.argmax(dim=1) - timing).abs()
    return float(error[eligible].sum()) * frame, int(eligible.sum())


@torch.inference_mode()
def score_group(group, center, scale, frame, device, models, scheduled):
    arms = (*models, "persistence")
    n_cells = len(group.cells if scheduled else group.values)
    horizon = s02_benchmark.HORIZON if scheduled else HORIZON
    counts = torch.zeros(n_cells, device=device, dtype=torch.int64)
    cell_totals = counts.new_zeros((len(arms), n_cells), dtype=torch.float64)
    horizon_totals = cell_totals.new_zeros((len(arms), horizon))
    horizon_counts = counts.new_zeros(horizon)
    peaks = [0.0] * len(arms)
    n_peaks = 0
    for ids, window, truth in batches(group, center, scale, frame, scheduled):
        for start in range(0, len(ids), BATCH_SIZE):
            batch = slice(start, start + BATCH_SIZE)
            cells = torch.as_tensor(ids[batch], device=device)
            y = truth[batch].to(device)
            tensors = (window.observations[batch], window.observed[batch], window.actions[batch], window.times)
            x = ForecastWindow(*(tensor.to(device) for tensor in tensors))
            valid = y.isfinite()
            points = valid.sum(dim=(1, 2))
            counts[cells] += points > 0
            horizon_counts += valid.sum(dim=(0, 2))
            last = torch.where(x.observed, torch.arange(x.history_length, device=device)[None, :, None], -1).max(1).values
            carry = x.observations.gather(1, last.clamp_min(0)[:, None])
            carry = torch.where(last[:, None] >= 0, carry, 0).expand_as(y)
            for i, arm in enumerate(arms):
                pred = carry if arm == "persistence" else models[arm](visible(x, arm))["point"]
                if not pred.isfinite().all():
                    raise ValueError(f"Nonfinite A1 forecast in {arm}")
                errors = torch.where(valid, (pred - y).abs(), 0).double()
                cell_totals[i, cells] += errors.sum(dim=(1, 2)) / points.clamp_min(1)
                horizon_totals[i] += errors.sum(dim=(0, 2))
                total, n = peak_error(y, pred, frame)
                peaks[i] += total
                if i == 0:
                    n_peaks += n
    scored = counts > 0
    if not scored.any():
        raise ValueError("The frozen A1 group has no scored cells")
    return {
        "scored_windows": int(counts.sum()),
        "scored_cells": int(scored.sum()),
        "scored_points_by_horizon": horizon_counts.tolist(),
        "scored_peak_trajectories": n_peaks,
        "arms": {
            arm: {
                "nmae": float((cell_totals[i, scored] / counts[scored]).mean()),
                "nmae_by_horizon": [float(a / b) if b else None
                                    for a, b in zip(horizon_totals[i].tolist(), horizon_counts.tolist())],
                "peak_time_mae_minutes": peaks[i] / n_peaks if n_peaks else None,
            } for i, arm in enumerate(arms)
        },
    }


def average_present(values):
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def run(payload, source, output, *, last_frame_and_schedule=False):
    registry = Registry.load()
    base = payload / "runs" / source
    baseline = base / f"{BASELINES[source]}-v1"
    official = base / f"{BASELINES[source]}-B03-h100-v1"
    manifest = payload / "data" / "manifests" / f"{source}.json"
    scheduled = source == "S02"
    if scheduled:
        frozen, groups = s02_models.load_frozen(baseline, manifest, 4)
        splits, frame = frozen["splits"], 1.0
    else:
        frozen, groups, splits, frame = load_frozen(registry, baseline, manifest)
    device, runtime = runtime_lock("B03", "cuda")
    full_arm = "history_and_schedule" if scheduled else "history"
    arms = ("last_frame", "history", full_arm) if scheduled else ("last_frame", full_arm)
    if last_frame_and_schedule:
        arms = ("last_frame_and_schedule", full_arm)
    settings = registry.method_runtimes["methods"]["B03"]["settings"]
    official_spec = read_document(official / "run-spec.json")
    if official_spec["baseline_protocol_sha256"] != digest(baseline / "run-spec.json"):
        raise ValueError("Full-history checkpoint was fitted on a different baseline")
    write_json(output / "run-spec.json", {
        "source": source, "task": "A1", "method": "B03", "arms": arms,
        "frozen_protocol_sha256": digest(baseline / "run-spec.json"),
        "full_history_run_sha256": digest(official / "run-spec.json"),
        "source_code_sha256": digest(Path(__file__)), "settings": settings,
        "fit": {"seed_plus_fold": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": STEP_SIZE},
        "observations": "Earlier reporter values and masks hidden together in last-frame arms. Clock and cohorts fixed.",
        "actions": "Channels zeroed for arms without the recorded schedule. Model dimensions fixed.",
        "secondary": {"peak": "unique interior future maximum, complete target, prominence above both endpoints",
                      "prominence_training_sd": PEAK_PROMINENCE, "prediction_argmax_tie": "earliest"},
    }, freeze=True)
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    folds = {}
    for fold, split in enumerate(splits.values(), start=1):
        checkpoint = output / f"B03.fold-{fold}.pt"
        metrics = output / f"fold-{fold}.metrics.json"
        if checkpoint.is_file() and metrics.is_file():
            folds[str(fold)] = read_document(metrics)
            continue
        train = [g for g in groups if split[str(g.file_id if scheduled else g.id)] == "train"]
        test = [g for g in groups if split[str(g.file_id if scheduled else g.id)] == "test"]
        if scheduled:
            center, scale = s02_benchmark.fit_scale(train)
            window, labels = s02_models.train_data(train, center, scale, device)
        else:
            center, scale = normalization(train)
            window, labels = train_data(train, center, scale, frame, device)
        seed = SEED + fold
        models = {}
        full_checkpoint = official / f"B03.fold-{fold}.pt"
        full_model = torch.load(full_checkpoint, map_location="cpu", weights_only=True)
        np.testing.assert_array_equal(full_model["feature_center"], center)
        np.testing.assert_array_equal(full_model["feature_scale"], scale)
        for arm in arms:
            torch.manual_seed(seed)
            model = registry.initialize_trajectory("B03", observations=window.observations.shape[-1],
                                                       actions=window.actions.shape[-1], outputs=labels.shape[-1]).to(device)
            if arm == full_arm:
                model.load_state_dict(full_model["state_dict"])
            else:
                print(source, fold, arm, len(labels), "training windows", flush=True)
                train_windows(model, visible(window, arm), labels, seed=seed, batch_size=BATCH_SIZE)
            models[arm] = model.eval()
        del window, labels
        grouped = {str(g.file_id if scheduled else g.id): score_group(g, center, scale, frame, device, models, scheduled)
                   for g in test}
        columns = {}
        for arm in (*arms, "persistence"):
            scores = [g["arms"][arm] for g in grouped.values()]
            columns[arm] = {"nmae": mean(s["nmae"] for s in scores),
                            "nmae_by_horizon": [average_present(values) for values
                                                in zip(*(s["nmae_by_horizon"] for s in scores), strict=True)],
                            "peak_time_mae_minutes": average_present(s["peak_time_mae_minutes"] for s in scores)}
        key = "within_replicate_macro_nmae" if scheduled else "fold_nmae"
        original = read_document(official / f"B03.fold-{fold}.metrics.json")
        reference = read_document(baseline / f"fold-{fold}.metrics.json")
        np.testing.assert_allclose([columns[full_arm]["nmae"], columns["persistence"]["nmae"]],
                                   [original[key]["B03"], reference[key]["persistence"]], rtol=1e-5, atol=1e-7)
        points = grouped.values()
        folds[str(fold)] = {"fold": fold, "frame_minutes": frame, "arms": columns, "groups": grouped,
                             "scored_windows": sum(g["scored_windows"] for g in points),
                             "scored_peak_trajectories": sum(g["scored_peak_trajectories"] for g in points),
                             "full_checkpoint_sha256": digest(full_checkpoint)}
        staged = checkpoint.with_suffix(".pt.tmp")
        torch.save({arm: model.cpu().state_dict() for arm, model in models.items() if arm != full_arm}, staged)
        staged.replace(checkpoint)
        write_json(metrics, folds[str(fold)])
        print(source, fold, {arm: values["nmae"] for arm, values in columns.items()}, flush=True)
    write_json(output / "summary.json", {"source": source, "folds": folds,
               "fold_mean_nmae": {arm: mean(fold["arms"][arm]["nmae"] for fold in folds.values())
                                  for arm in (*arms, "persistence")}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--source", choices=BASELINES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--last-frame-and-schedule", action="store_true",
                        help="Fit only the S02 last-frame arm with the known schedule")
    args = parser.parse_args()
    if args.last_frame_and_schedule and args.source != "S02":
        parser.error("Only S02 has the frozen schedule for this arm")
    output = args.output.resolve()
    if output.is_relative_to((args.payload / "runs").resolve()):
        parser.error("Use a sensitivity-analysis directory outside the indexed runs")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.payload.resolve(), args.source, output, last_frame_and_schedule=args.last_frame_and_schedule)


if __name__ == "__main__":
    main()
