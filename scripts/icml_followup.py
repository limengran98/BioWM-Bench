"""Run the frozen S13 observation update and S02 one-measurement replay."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from biowm import s02_benchmark as s02, s02_models, s13_strain_prefix as s13
from biowm.bergen_benchmark import reference_forecast, write_json
from biowm.prefix_models import predict
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.trajectory_models import ForecastWindow, initialize


SEED = 20261208
PROTOCOL_SHA = "5797e1b26573bbc8f384a3406fc17596e01ff0783fa7949aab7fce4ce64f9c47"
DEVICE = torch.device("cpu")
S13_METHODS = ("GRU", "ARX", "persistence", "linear_trend")


def read(path):
    return json.loads(path.read_text())


def describe(values):
    values = np.array(values, dtype=float)
    draws = np.random.default_rng(SEED).choice(values, (20000, len(values)), replace=True)
    return {"mean": float(values.mean()), "ci95": np.quantile(draws.mean(1), [.025, .975]).tolist(),
            "n": len(values), "positive": int((values > 0).sum())}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def s13_window(history):
    return ForecastWindow(history.unsqueeze(-1), history.isfinite().unsqueeze(-1),
                          history.new_zeros((len(history), s13.HISTORY + s13.HORIZON, 0)),
                          torch.arange(s13.HISTORY + s13.HORIZON, dtype=history.dtype))


def s13_training(training, center, scale, seed):
    generator = torch.Generator().manual_seed(seed)
    parts = []
    for _, values in training:
        points = s13.windows(values, center, scale)
        available = points[..., s13.HISTORY - 1].isfinite() & points[..., s13.HISTORY:].isfinite().any(-1)
        parts.append(points[available])
    samples = torch.cat(parts)
    samples = samples[torch.randperm(len(samples), generator=generator)[:32768]]
    torch.manual_seed(seed)
    model = initialize("B03", observations=1, actions=0, outputs=1, settings={"hidden": 32, "layers": 1})
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(4):
        for batch in torch.randperm(len(samples), generator=generator).split(512):
            current = samples[batch]
            observed = current[:, :s13.HISTORY]
            targets = current[:, s13.HISTORY:]
            valid = targets.isfinite()
            points = model(s13_window(observed))["point"].squeeze(-1)
            loss = (points[valid] - targets[valid]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model.eval(), len(samples)


@torch.inference_mode()
def s13_movie(parts, models, center, scale):
    n_roi = len(parts[0][0])
    totals = np.zeros((2, len(S13_METHODS), n_roi))
    counts = np.zeros(n_roi, dtype=np.int64)
    for _, values in parts:
        windows = s13.windows(values, center, scale)
        history, future = windows[..., :s13.HISTORY], windows[..., s13.HISTORY:]
        eligible = history[..., -1].isfinite() & future.isfinite().any(-1)
        roi = eligible.nonzero()[:, 0].numpy()
        counts += np.bincount(roi, minlength=n_roi)
        histories, targets = history[eligible], future[eligible].numpy()
        if not len(histories):
            continue
        for index in range(2):
            visible = histories.clone()
            if index == 0:
                visible[:, -1] = torch.nan
            request = s13_window(visible)
            forecast = [predict(model, request, DEVICE)["point"].squeeze(-1).numpy() for model in models]
            forecast += [reference_forecast(name, request).squeeze(-1) for name in S13_METHODS[2:]]
            n = np.isfinite(targets).sum(-1)
            for method, point in enumerate(forecast):
                if not np.isfinite(point).all():
                    raise ValueError("S13 produced a nonfinite prediction")
                error = np.nansum(np.abs(point - targets), axis=1, dtype=np.float64) / n
                totals[index, method] += np.bincount(roi, weights=error, minlength=n_roi)
    valid = counts > 0
    if not valid.any():
        raise ValueError("S13 movie has no scored ROI")
    return (totals[:, :, valid] / counts[valid]).mean(-1), int(counts.sum())


def s13_experiment(payload, output):
    root = payload / "pilot-runs/S13/a1-strain-prefix-candidate-v1"
    spec_path = root / "run-spec.json"
    spec = read(spec_path)
    if digest(spec_path) != digest(Path("docs/benchmark-index/s13-strain-prefix-run-spec.json")):
        raise ValueError("S13 physical dataset differs from the published candidate split")
    if digest(root / "calendar-audit.json") != spec["calendar_audit_sha256"]:
        raise ValueError("S13 calendar audit differs from the candidate split")
    a1 = read(root / "verification.json")
    if a1["run_spec_sha256"] != digest(spec_path):
        raise ValueError("S13 ARX checkpoint audit belongs to another protocol")
    movies = s13.load_recordings(root, spec, DEVICE)
    registry = Registry.load()
    scores, date_rows = [], []
    for fold, strain in enumerate(sorted(spec["strains"]), 1):
        training = [section for key, parts in movies.items() if key[0] != strain for section in parts]
        center, scale = s13.normalize(training)
        gru, n_train = s13_training(training, center, scale, SEED + fold)
        arx_path = root / "primary" / f"{strain}.pt"
        arx = registry.initialize_trajectory("B01", observations=1, actions=0, outputs=1).eval()
        arx.load_state_dict(torch.load(arx_path, map_location="cpu", weights_only=True))
        values = defaultdict(list)
        windows_by_date = defaultdict(int)
        for (label, date, _, _), parts in movies.items():
            if label == strain:
                measures, n_windows = s13_movie(parts, (gru, arx), center, scale)
                values[date].append(measures)
                windows_by_date[date] += n_windows
        if set(values) != set(spec["strains"][strain]) or sum(windows_by_date.values()) != a1["windows"][strain]:
            raise ValueError("S13 A4 cohort differs from the frozen A1 candidate")
        daily = {date: np.mean(results, axis=0) for date, results in values.items()}
        average = np.mean(list(daily.values()), axis=0)
        expected = [a1["folds"][strain][k] for k in ("B01", "persistence", "linear_trend")]
        np.testing.assert_allclose(average[1, 1:], expected, atol=2e-7, rtol=2e-5)
        for date, measurements in sorted(daily.items()):
            for method, (before, after) in zip(S13_METHODS, measurements.T, strict=True):
                date_rows.append({"strain": strain, "date": date, "method": method, "windows": windows_by_date[date],
                                  "before": before, "after": after, "reduction": before - after})
        reductions = average[0] - average[1]
        for i, method in enumerate(S13_METHODS):
            scores.append({"strain": strain, "method": method, "dates": len(daily), "training_windows": n_train,
                           "windows": sum(windows_by_date.values()), "before": average[0, i], "after": average[1, i],
                           "reduction": reductions[i], "extra_vs_persistence": reductions[i] - reductions[2],
                           "extra_vs_linear_trend": reductions[i] - reductions[3]})
        print("S13", strain, n_train, sum(windows_by_date.values()), flush=True)
    write_csv(output / "s13_by_date.csv", date_rows)
    write_csv(output / "s13_by_strain.csv", scores)
    return {method: {key: describe([r[key] for r in scores if r["method"] == method])
                     for key in ("before", "after", "reduction", "extra_vs_persistence", "extra_vs_linear_trend")}
            for method in S13_METHODS}


def peak_event(target):
    complete = np.isfinite(target).all(-1)
    finite = np.where(np.isfinite(target), target, -np.inf)
    peak = finite.argmax(-1)
    top = np.take_along_axis(finite, peak[..., None], axis=-1).squeeze(-1)
    endpoint = np.maximum(finite[..., 0], finite[..., -1])
    eligible = complete & (peak > 0) & (peak < s02.HORIZON - 1)
    eligible &= (finite == top[..., None]).sum(-1) == 1
    eligible &= top >= endpoint + 0.25
    return peak, eligible


def minute_votes(peaks, visible):
    choices = np.arange(s02.HORIZON)
    return ((np.abs(peaks[..., None] - choices) <= 1) & visible[..., None]).sum(axis=-2)


def s02_train_minute(training, center, scale):
    fields = []
    for field in training:
        inputs, target = s02.field_windows(field, center, scale)
        origin = inputs.observed[:, -1, 0].numpy().reshape(target.shape[:2])
        peak, evaluable = peak_event(target)
        eligible = origin & evaluable
        if eligible.any():
            fields.append(minute_votes(peak, eligible).sum(axis=0) / eligible.sum())
    if not fields:
        raise ValueError("S02 training folds have no clear peaks")
    return np.mean(fields, axis=0).argmax()


@torch.inference_mode()
def s02_field(field, models, center, scale, train_minute):
    inputs, target = s02.field_windows(field, center, scale)
    cohort_shape = len(field.starts), len(field.cells)
    origin = inputs.observed[:, -1, 0].numpy().reshape(cohort_shape)
    decisions = {}
    forecasts = {}
    for method, model in models.items():
        point = predict(model, inputs, DEVICE)["point"].numpy().reshape(*cohort_shape, s02.HORIZON)
        if not np.isfinite(point).all():
            raise ValueError("S02 produced a nonfinite prediction")
        decisions[method] = minute_votes(point.argmax(-1), origin).argmax(-1)
        forecasts[method] = point
    decisions.update(midpoint=np.full(len(origin), s02.HORIZON // 2),
                     train_fixed=np.full(len(origin), train_minute))

    # Labels and their missingness enter only after every real policy has chosen.
    forecasting = {method: s02.summarize_errors(point - target)["nmae"] for method, point in forecasts.items()}
    peak, evaluable = peak_event(target)
    eligible = origin & evaluable
    decisions["oracle"] = minute_votes(peak, eligible).argmax(-1)
    rows = []
    for method, minute in decisions.items():
        error = np.abs(minute[:, None] - peak)
        rows.append({"field": field.file_id, "replicate": field.replicate, "policy": method,
                     "decisions": int(origin.any(axis=1).sum()), "origin_observed": int(origin.sum()),
                     "complete_targets": int((origin & np.isfinite(target).all(-1)).sum()),
                     "eligible_peaks": int(eligible.sum()), "hits": int(((error <= 1) & eligible).sum()),
                     "absolute_minutes": int(error[eligible].sum()), "train_fixed_minute": train_minute + 1,
                     "forecast_nmae": forecasting.get(method)})
    return rows


def s02_experiment(payload, output):
    root = payload / "runs/S02"
    baseline, gru = (root / k for k in ("a1-binary-v1", "a1-binary-B03-h100-v1"))
    spec, fields = s02_models.load_frozen(baseline, payload / "data/manifests/S02.json", 4)
    if read(gru / "run-spec.json")["baseline_protocol_sha256"] != digest(baseline / "run-spec.json"):
        raise ValueError("S02 GRU is from another protocol")
    registry = Registry.load()
    rows, folds = [], []
    for fold, split in spec["splits"].items():
        train = [f for f in fields if split[f.file_id] == "train"]
        test = [f for f in fields if split[f.file_id] == "test"]
        center, scale = s02.fit_scale(train)
        models = {}
        for name, method, directory in (("GRU", "B03", gru), ("ARX", "B01", baseline)):
            ckpt = torch.load(directory / f"{method}.fold-{fold}.pt", map_location="cpu", weights_only=True)
            np.testing.assert_allclose([center, scale], [ckpt["feature_center"], ckpt["feature_scale"]], rtol=1e-8)
            model = registry.initialize_trajectory(method, observations=1, actions=1, outputs=1)
            model.load_state_dict(ckpt["state_dict"])
            models[name] = model.eval()
        minute = s02_train_minute(train, center, scale)
        held_out = [row for field in test for row in s02_field(field, models, center, scale, minute)]
        rows.extend(held_out)
        for policy in ("GRU", "ARX", "midpoint", "train_fixed", "oracle"):
            group = [r for r in held_out if r["policy"] == policy]
            available = [r for r in group if r["eligible_peaks"]]
            nmae = mean(r["forecast_nmae"] for r in group) if policy in models else None
            if policy in models:
                method, directory, token = ("B03", gru, "B03.") if policy == "GRU" else ("B01", baseline, "")
                expected = read(directory / f"{token}fold-{fold}.metrics.json")["within_replicate_macro_nmae"][method]
                np.testing.assert_allclose(nmae, expected, rtol=2e-5, atol=1e-7)
            folds.append({"replicate": int(fold), "policy": policy, "fields": len(group),
                          "fields_with_peaks": len(available), "train_fixed_minute": minute + 1,
                          "decisions": sum(r["decisions"] for r in group),
                          "origin_observed": sum(r["origin_observed"] for r in group),
                          "eligible_peaks": sum(r["eligible_peaks"] for r in group),
                          "hit_rate": mean(r["hits"] / r["eligible_peaks"] for r in available),
                          "peak_time_mae_minutes": mean(r["absolute_minutes"] / r["eligible_peaks"] for r in available),
                          "forecast_nmae": nmae})
        print("S02", fold, len(test), minute + 1, flush=True)
    write_csv(output / "s02_by_field.csv", rows)
    write_csv(output / "s02_by_replicate.csv", folds)
    hit_by = {method: [r["hit_rate"] for r in folds if r["policy"] == method]
              for method in ("GRU", "ARX", "midpoint", "train_fixed", "oracle")}
    return {"hit_rate": {name: describe(values) for name, values in hit_by.items()},
            "gru_minus": {name: describe(np.asarray(hit_by["GRU"]) - values)
                          for name, values in hit_by.items() if name != "GRU"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("s13", "s02"))
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if digest(args.output / "protocol.json") != PROTOCOL_SHA:
        raise ValueError("The protocol must match the prespecified analysis.")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    experiment = s13_experiment if args.experiment == "s13" else s02_experiment
    results = experiment(args.payload.resolve(), args.output)
    write_json(args.output / f"{args.experiment}_summary.json", {
        "protocol_sha256": PROTOCOL_SHA, "scorer_sha256": digest(Path(__file__)),
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__},
        "results": results,
    }, freeze=True)


if __name__ == "__main__":
    main()
