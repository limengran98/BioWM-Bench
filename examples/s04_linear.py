"""Fit a CPU ridge forecaster on each S04 training fold and write A1/A4 predictions."""

import argparse
import json
from pathlib import Path

import numpy as np


def design(history, center, scale):
    observed = np.isfinite(history)
    standardized = np.where(observed, (history - center) / scale, 0)
    return np.column_stack((standardized, observed, np.ones(len(history))))


def fit(values, frames, history, horizon, stride, center, scale):
    width = history + horizon
    windows = np.lib.stride_tricks.sliding_window_view(values, width, axis=1)[:, ::stride]
    eligible = np.isfinite(windows[:, :, history - 1])
    if frames is not None:
        ends = np.arange(windows.shape[1]) * stride + width
        eligible &= ends <= frames[:, None]
    windows = windows[eligible]
    past, future = windows[:, :history], windows[:, history:]
    hidden = past.copy()
    hidden[:, -1] = np.nan
    features = np.concatenate((design(past, center, scale), design(hidden, center, scale)))
    labels = np.tile((future - center) / scale, (2, 1))
    penalty = np.eye(features.shape[1])
    penalty[-1, -1] = 0
    coefficients = []
    for target in labels.T:
        valid = np.isfinite(target)
        x = features[valid]
        coefficients.append(np.linalg.solve(x.T @ x + penalty, x.T @ target[valid]))
    return np.column_stack(coefficients)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    release = manifest["release"]
    args.output.mkdir(parents=True)
    for fold in release["folds"]:
        source = args.bundle / f"fold-{fold}"
        scaling = manifest["normalization"][fold]
        center, scale = scaling["center"], scaling["scale"]
        with np.load(source / "train.npz", allow_pickle=False) as data:
            weights = fit(data["values"], data.get("frames"), release["history_frames"], release["horizon_frames"],
                          release["stride_frames"], center, scale)
        predictions = {}
        for view in ("before", "after"):
            with np.load(source / f"{view}.npz", allow_pickle=False) as data:
                predictions["id"] = data["id"]
                predictions[view] = design(data["history"], center, scale) @ weights * scale + center
        np.savez_compressed(args.output / f"fold-{fold}.npz", **predictions)


if __name__ == "__main__":
    main()
