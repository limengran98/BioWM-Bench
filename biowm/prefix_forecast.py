"""Closed-form B01 and reference scoring for frame-indexed reporter trajectories."""

import numpy as np
import torch

from .bergen_benchmark import RIDGE, reference_forecast
from .trajectory_models import ForecastWindow


METHODS = ("B01", "mean", "persistence", "linear_trend")
METRICS = ("normalized_mae", "normalized_rmse")
HISTORY = 8
HORIZON = 4
FRAME_MINUTES = 5


def normalization(training):
    totals = np.zeros((3, training[0].values.shape[-1]), dtype=np.float64)
    for well in training:
        values = well.values.astype(np.float64)
        totals += [np.isfinite(values).sum(axis=(0, 1)), np.nansum(values, axis=(0, 1)),
                   np.nansum(np.square(values), axis=(0, 1))]
    count, total, squares = totals
    center = total / count
    scale = np.sqrt(squares / count - np.square(center))
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("the training reporters need finite nonzero scales")
    return center, scale


def fit(model, wells, center, scale):
    width = model.readout.in_features + 1
    gram = np.zeros((len(center), width, width))
    rhs = np.zeros((len(center), width))
    for well in wells:
        for start in well.starts:
            middle = start + HISTORY
            z = (well.values[well.eligible(start), middle - model.lags:middle + 1] - center) / scale
            past, label = z[:, :-1], z[:, -1]
            inputs = np.concatenate((np.nan_to_num(past), np.isfinite(past)), axis=-1).reshape(len(past), width - 1)
            inputs = np.column_stack((inputs, np.ones(len(past))))
            for feature in range(len(center)):
                observed = np.isfinite(label[:, feature])
                x = inputs[observed]
                gram[feature] += x.T @ x
                rhs[feature] += x.T @ label[observed, feature]
    penalty = np.eye(width) * RIDGE
    penalty[-1, -1] = 0
    beta = np.linalg.solve(gram + penalty, rhs[..., None])[..., 0]
    with torch.no_grad():
        model.readout.weight.copy_(torch.from_numpy(beta[:, :-1]))
        model.readout.bias.copy_(torch.from_numpy(beta[:, -1]))


def forecast_window(values, frame_minutes):
    observations = values[:, :HISTORY]
    return ForecastWindow(observations, observations.isfinite(), values.new_zeros((len(values), HISTORY + HORIZON, 0)),
                          torch.arange(HISTORY + HORIZON, device=values.device, dtype=values.dtype) * frame_minutes)


def score(well, model, center, scale, *, frame_minutes=FRAME_MINUTES, method="B01"):
    methods = METHODS if method == "B01" else (method,)
    cell_scores = np.zeros((len(methods), len(METRICS), len(well.values)), dtype=np.float64)
    windows_by_cell = np.zeros(len(well.values), dtype=np.int64)
    missing = 0
    for start in well.starts:
        cells = np.flatnonzero(well.eligible(start))
        if not len(cells):
            continue
        z = ((well.values[cells, start:start + HISTORY + HORIZON] - center) / scale).astype(np.float32)
        window = forecast_window(torch.from_numpy(z), frame_minutes)
        window.validate(fixed_step=True)
        truth = z[:, HISTORY:]
        counts = np.isfinite(truth).sum(axis=(1, 2))
        valid = counts > 0
        missing += int((~valid).sum())
        cells, truth = cells[valid], truth[valid]
        windows_by_cell[cells] += 1
        for i, name in enumerate(methods):
            with torch.inference_mode():
                point = model(window)["point"].numpy() if name == method else reference_forecast(name, window)
            if not np.isfinite(point).all():
                raise ValueError(f"nonfinite {name} prediction in recording {well.id}")
            error = point[valid] - truth
            cell_scores[i, 0, cells] += np.nansum(np.abs(error), axis=(1, 2)) / counts[valid]
            cell_scores[i, 1, cells] += np.sqrt(np.nansum(np.square(error), axis=(1, 2)) / counts[valid])
    scored = windows_by_cell > 0
    if not scored.any():
        raise ValueError(f"no scored targets in recording {well.id}")
    averages = (cell_scores[:, :, scored] / windows_by_cell[scored]).mean(axis=-1)
    return {"methods": {name: dict(zip(METRICS, values.tolist())) for name, values in zip(methods, averages)},
            "scored_windows": int(windows_by_cell.sum()), "scored_cells": int(scored.sum()),
            "windows_without_truth": missing}
