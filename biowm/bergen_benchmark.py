"""Run the controlled M03-A1 benchmark on both published workbooks."""

import argparse
from collections import defaultdict
import fcntl
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
from statistics import mean
import time

import numpy as np
import torch

from . import bergen
from .interfaces import Prediction, RunConfig
from .metrics import Score, normalized_error, summarize_scores
from .registry import Registry
from .trajectory_models import ForecastWindow

REFERENCES = ("mean", "persistence", "linear_trend")
ARCHITECTURES = tuple(f"B{i:02}" for i in range(1, 9))
SEED = 20261122
EPOCHS = 12
BATCH_SIZE = 64
STEP_SIZE = 1e-3
RIDGE = 1e-3


def write_json(path, document, *, freeze=False):
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if freeze and path.is_file():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"refusing to replace frozen benchmark configuration {path}")
        return
    extra = path.with_suffix(path.suffix + ".tmp")
    extra.write_text(payload, encoding="utf-8")
    extra.replace(path)


def pack(examples, center, scale):
    history, plans, labels = [], [], []
    for request, target in examples:
        times = sorted({obs.sampled_at for obs in request.observations})
        index = {(obs.sampled_at, obs.channel): obs.value for obs in request.observations}
        if len(times) != bergen.HISTORY_FRAMES or times[-1] != request.origin:
            raise ValueError(f"unexpected observation grid {request.example_id}")
        history.append([[index[(t, f)] for f in bergen.FEATURES] for t in times])
        grid = times + list(request.targets_at)
        if any(right - left != bergen.FRAME_MINUTES for left, right in zip(grid, grid[1:])):
            raise ValueError(f"uneven M03 observation clock {request.example_id}")
        plans.append([[float(any(a.channel == "nacl_step" and a.start <= t and
                                  (a.stop is None or t < a.stop) for a in request.actions))] for t in grid])
        labels.append(target.value)
    if not history:
        raise ValueError("empty frozen partition")
    length = bergen.HISTORY_FRAMES + bergen.HORIZON_FRAMES
    history = (np.array(history, dtype=np.float32) - center) / scale
    inputs = ForecastWindow(torch.from_numpy(history), torch.from_numpy(np.isfinite(history)),
                            torch.tensor(plans, dtype=torch.float32), torch.arange(length, dtype=torch.float32))
    inputs.validate(fixed_step=True)
    return inputs, (torch.tensor(np.asarray(labels, dtype=np.float32)) - center) / scale


def standardize(training):
    rows = [o.value for req, _ in training for o in req.observations]
    reference = np.asarray(rows, dtype=np.float32).reshape(-1, len(bergen.FEATURES))
    center = np.nanmean(reference, axis=0)
    scale = np.nanstd(reference, axis=0)
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("training-only channel scales must be finite and positive")
    return center, scale


def train_arx(model, window, truth):
    available = window.observed[:, -model.lags:]
    values = window.observations[:, -model.lags:].nan_to_num()
    history = torch.cat((values, available.float()), dim=-1).flatten(1)
    action = window.actions[:, window.history_length]
    x = torch.cat((history, action, torch.ones((len(history), 1))), dim=-1).double()
    weights = []
    for feature in truth[:, 0].T:
        valid = feature.isfinite()
        matrix = x[valid]
        penalty = torch.eye(x.shape[-1], dtype=torch.float64) * RIDGE
        penalty[-1, -1] = 0
        weights.append(torch.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ feature[valid].double()))
    betas = torch.stack(weights)
    with torch.no_grad():
        model.readout.weight.copy_(betas[:, :-1])
        model.readout.bias.copy_(betas[:, -1])


def train_windows(model, window, labels, *, seed, batch_size=BATCH_SIZE):
    generator = torch.Generator(device=labels.device).manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=STEP_SIZE)
    for _ in range(EPOCHS):
        batches = torch.randperm(len(labels), generator=generator, device=labels.device).split(batch_size)
        for indexes in batches:
            subset = ForecastWindow(window.observations[indexes], window.observed[indexes],
                                    window.actions[indexes], window.times)
            expected = labels[indexes]
            visible = expected.isfinite()
            if not visible.any():
                continue
            forecast = model(subset)["point"]
            loss = (forecast[visible] - expected[visible]).square().mean()
            if not loss.isfinite():
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()


def reference_forecast(method, window):
    history = window.observations.numpy()
    observed = window.observed.numpy()
    steps = np.arange(window.history_length, dtype=np.float32)[None, :, None]
    clock = np.arange(window.history_length, len(window.times), dtype=np.float32)[None, :, None]
    shape = (len(history), len(window.times) - window.history_length, history.shape[-1])
    if method == "mean":
        return np.zeros(shape, dtype=np.float32)
    if method == "persistence":
        latest = np.where(observed, steps, -1).argmax(axis=1, keepdims=True)
        last = np.take_along_axis(history, latest, axis=1)
        return np.broadcast_to(np.nan_to_num(last), shape)
    count = observed.sum(axis=1, keepdims=True).clip(min=1)
    time_mean = (observed * steps).sum(axis=1, keepdims=True) / count
    y = np.nan_to_num(history)
    signal_mean = y.sum(axis=1, keepdims=True) / count
    variation = np.where(observed, steps - time_mean, 0)
    slope = (variation * y).sum(axis=1, keepdims=True) / np.square(variation).sum(axis=1, keepdims=True).clip(min=1)
    return signal_mean + slope * (clock - time_mean)


def evaluate(examples, points, scale):
    if len(examples) != len(points):
        raise ValueError("the forecast count must match the frozen scoring examples")
    scores = defaultdict(list)
    per_horizon = defaultdict(list)
    missing = 0
    for (request, target), forecast in zip(examples, points):
        prediction = Prediction(request.example_id, request.target_type, request.targets_at, request.target_features,
                                point=tuple(tuple(float(value) for value in row) for row in forecast))
        prediction.validate_against(target)
        error = normalized_error(target.value, prediction.point, scale)
        if error is None:
            missing += 1
            continue
        colony, cell, _ = request.example_id.rsplit("/", 2)
        group = (target.independent_unit_id, colony, cell)
        scores[group].append(error)
        for horizon, (observed, expected) in enumerate(zip(target.value, prediction.point), start=1):
            mae = normalized_error((observed,), (expected,), scale)
            rmse = normalized_error((observed,), (expected,), scale, squared=True)
            if mae is not None:
                per_horizon[(horizon, "normalized_mae", *group)].append(mae)
                per_horizon[(horizon, "normalized_rmse", *group)].append(rmse)

    def aggregates(by_cell):
        colony = defaultdict(list)
        experiments = defaultdict(list)
        for (experiment, key, _), values in by_cell.items():
            colony[(experiment, key)].append(mean(values))
        for (experiment, _), values in colony.items():
            experiments[experiment].append(mean(values))
        return {unit: {"score": mean(values), "colonies": len(values)} for unit, values in experiments.items()}

    metrics = defaultdict(dict)
    for (horizon, metric, *group), values in per_horizon.items():
        metrics[(horizon, metric)][tuple(group)] = values
    return {"normalized_mae": aggregates(scores), "missing_truth_windows": missing,
            "scored_windows": len(examples) - missing,
            "by_horizon": {f"{h * bergen.FRAME_MINUTES}min/{metric}": aggregates(values)
                           for (h, metric), values in sorted(metrics.items())}}


def run(output, manifest, methods):
    registry = Registry.load()
    registry.validate()
    data = registry.dataset_adapter("M03")
    experiment = {"source": "M03", "source_protocol": bergen.CONVERSION, "track": "controlled",
                  "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": STEP_SIZE, "ridge": RIDGE,
                  "training_scale": "population standard deviation of visible training observations",
                  "normalization": "group by cell, colony, experiment, then source macro",
                  "model_clock": "relative time in sampling intervals", "device": "cpu",
                  "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
                  "architecture_sha256": hashlib.sha256(Path(__file__).with_name("trajectory_models.py").read_bytes()).hexdigest()}
    write_json(output / "run-spec.json", experiment, freeze=True)
    packages = {"numpy": np.__version__, "torch": str(torch.__version__)}
    for distribution in ("torchdiffeq", "torchcde", "torchsde", "scipy", "trampoline"):
        try:
            packages[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
    write_json(output / "runtime-lock.json", {"python": platform.python_version(), "device": "cpu",
               "torch_threads": torch.get_num_threads(), "packages": packages}, freeze=True)
    scores = defaultdict(list)
    for fold in (1, 2, 3):
        frozen, _, _ = bergen.prepare_fold(manifest, fold)
        split_path = output / f"fold-{fold}.json"
        write_json(split_path, frozen, freeze=True)
        card = data.data_card(split_path)
        train = tuple(data.examples(split_path, "A1", bergen.VARIANT, "train"))
        test = tuple(data.examples(split_path, "A1", bergen.VARIANT, "test"))
        center, scale = standardize(train)
        train_window, train_labels = pack(train, center, scale)
        test_window, _ = pack(test, center, scale)
        for method in methods:
            before = time.monotonic()
            settings = {"fold": fold, "scale": scale.tolist(), "center": center.tolist(),
                        "train_windows": len(train), "test_windows": len(test), "train_cells": len({q.observations[0].entity_id for q, _ in train}),
                        "test_cells": len({q.observations[0].entity_id for q, _ in test})}
            if method in REFERENCES:
                normalized = reference_forecast(method, test_window)
            else:
                torch.manual_seed(SEED + fold)
                np.random.seed(SEED + fold)
                model = registry.initialize_trajectory(method, observations=2, outputs=2, actions=1)
                if method == "B01":
                    train_arx(model, train_window, train_labels)
                else:
                    train_windows(model, train_window, train_labels, seed=SEED + fold)
                model.eval()
                with torch.no_grad():
                    normalized = np.concatenate([model(ForecastWindow(test_window.observations[ix],
                        test_window.observed[ix], test_window.actions[ix], test_window.times))["point"].numpy()
                        for ix in torch.arange(len(test)).split(BATCH_SIZE)])
                path = output / f"{method}.fold-{fold}.pt"
                temp = path.with_suffix(".pt.tmp")
                torch.save({"method": method, "fold": fold, "state_dict": model.state_dict(),
                            "feature_center": center.tolist(), "feature_scale": scale.tolist()}, temp)
                temp.replace(path)
                settings["checkpoint"] = str(path)
            points = normalized * scale + center
            revision = registry.by_method.get(method, {}).get("revision", "reference-v1")
            info = RunConfig(card.source_id, card.source_version, registry.protocol["version"], method,
                             revision, SEED + fold, "controlled", "M03-A1 initial controlled run")
            outcome = evaluate(test, points, scale.tolist())
            outcome.update(settings)
            outcome.update({"run": vars(info), "wall_seconds": round(time.monotonic() - before, 3)})
            write_json(output / f"{method}.fold-{fold}.metrics.json", outcome)
            scores[method].extend(Score("M03", unit, values["score"], "scored")
                                  for unit, values in outcome["normalized_mae"].items())
            print(method, f"fold={fold}", f"test={len(test)}", f"nMAE={mean(s.value for s in scores[method]):.5f}", flush=True)
    summary_path = output / "summary.json"
    combined = json.loads(summary_path.read_text())["methods"] if summary_path.is_file() else {}
    combined.update({method: summarize_scores(rows) for method, rows in scores.items()})
    write_json(summary_path, {"source": "M03", "task": "A1", "samples": card.counts.cells,
                              "windows": card.counts.prediction_windows, "methods": combined})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", choices=(*REFERENCES, *ARCHITECTURES),
                        default=(*REFERENCES, "B01", "B03"))
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("choose each method only once")
    torch.set_num_threads(1)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(output, args.manifest.resolve(), args.methods)


if __name__ == "__main__":
    main()
