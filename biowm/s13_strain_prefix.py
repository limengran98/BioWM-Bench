"""Score S13 raw observed-frame prefixes with one screened strain held out."""

import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from .bergen_benchmark import RIDGE, write_json
from .evidence import equal_checkpoint, read_document
from .o02_benchmark import file_sha256
from .prefix_forecast import HISTORY, HORIZON
from .prefix_models import runtime_lock
from .registry import Registry
from .trajectory_models import ForecastWindow


VARIANT = "islet_observed_frames_leave_strain_out_candidate_v1"
METHODS = ("B01", "mean", "persistence", "linear_trend")
LANES = ("primary", "replay")


def load_recordings(root, spec, device):
    grouped = defaultdict(list)
    for row in spec["segments"]:
        path = root / row["file"]
        if file_sha256(path) != row["sha256"] or row["date"] not in spec["strains"][row["strain"]]:
            raise ValueError(f"S13 recording differs from the candidate split: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            values = torch.as_tensor(data["values"], device=device)
            roi = tuple(data["roi_ids"].tolist())
            seconds = data["seconds"]
        if (values.shape != (row["roi_columns"], row["frames"]) or len(roi) != len(set(roi)) or
                len(seconds) != row["frames"] or not np.isfinite(seconds).all() or not (np.diff(seconds) > 0).all()):
            raise ValueError(f"S13 recording axes differ for {path.name}")
        key = (row["strain"], row["date"], row["workbook"], row["movie"])
        grouped[key].append((roi, values))
    for key, sections in grouped.items():
        if len({roi for roi, _ in sections}) != 1:
            raise ValueError(f"S13 native movie ROI ordering differs between continuous segments for {key[-1]}")
    return grouped


def normalize(training):
    observed = torch.cat([values[values.isfinite()].double() for _, values in training])
    scale, center = torch.std_mean(observed, correction=0)
    if not bool(scale > 0) or not bool(center.isfinite()):
        raise ValueError("S13 training-only ratio scale is invalid")
    return center, scale


def windows(values, center, scale):
    return ((values - center) / scale).unfold(1, HISTORY + HORIZON, HORIZON)


def fit(registry, training, center, scale, device):
    model = registry.initialize_trajectory("B01", observations=1, actions=0, outputs=1).to(device).eval()
    width = model.readout.in_features + 1
    gram = torch.eye(width, device=device, dtype=torch.float64) * RIDGE
    gram[-1, -1] = 0
    rhs = torch.zeros(width, device=device, dtype=torch.float64)
    count = 0
    for _, values in training:
        candidates = windows(values, center, scale)
        usable = candidates[..., HISTORY - 1:HISTORY + 1].isfinite().all(dim=-1)
        prefix = candidates[..., HISTORY - model.lags:HISTORY][usable]
        visible = prefix.isfinite()
        inputs = torch.stack((torch.where(visible, prefix, 0), visible), dim=-1).flatten(1).double()
        design = torch.cat((inputs, torch.ones_like(inputs[:, :1])), dim=1)
        gram += design.T @ design
        rhs += design.T @ candidates[..., HISTORY][usable].double()
        count += len(design)
    if count == 0:
        raise ValueError("The S13 training split has no measured first targets")
    theta = torch.linalg.solve(gram, rhs)
    if not bool(theta.isfinite().all()):
        raise ValueError("S13 B01 fitted nonfinite weights")
    with torch.no_grad():
        model.readout.weight.copy_(theta[:-1].unsqueeze(0))
        model.readout.bias.copy_(theta[-1:])
    return model, count


def forecasts(model, history):
    clock = torch.arange(HISTORY + HORIZON, device=history.device, dtype=history.dtype)
    visible = history.isfinite()
    request = ForecastWindow(history[..., None], visible[..., None],
                             history.new_zeros((len(history), HISTORY + HORIZON, 0)), clock)
    model_score = model(request)["point"].squeeze(-1)
    available = visible.sum(dim=1, keepdim=True).clamp_min(1)
    finite = torch.where(visible, history, 0)
    x = clock[:HISTORY]
    x_center, y_center = (visible * x).sum(dim=1, keepdim=True) / available, finite.sum(dim=1, keepdim=True) / available
    dx = torch.where(visible, x - x_center, 0)
    slope = (dx * (finite - y_center)).sum(dim=1, keepdim=True) / dx.square().sum(dim=1, keepdim=True).clamp_min(1)
    return (model_score, torch.zeros_like(model_score), history[:, -1:].expand_as(model_score),
            y_center + slope * (clock[HISTORY:] - x_center))


@torch.inference_mode()
def score_movie(model, sections, center, scale):
    roi, first = sections[0]
    sums = torch.zeros((len(roi), len(METHODS)), dtype=torch.float64, device=first.device)
    by_roi = torch.zeros(len(roi), dtype=torch.int64, device=first.device)
    missing = 0
    for _, values in sections:
        points = windows(values, center, scale)
        origin = points[..., HISTORY - 1].isfinite()
        valid = points[..., HISTORY:].isfinite()
        measurable = origin & valid.any(dim=-1)
        missing += int((origin & ~measurable).sum())
        by_roi += measurable.sum(dim=1)
        truth = points[..., HISTORY:][measurable]
        mask = truth.isfinite()
        for index, guess in enumerate(forecasts(model, points[..., :HISTORY][measurable])):
            if not bool(guess.isfinite().all()):
                raise ValueError("S13 forecasting produced a nonfinite nMAE input")
            per_window = torch.where(mask, (guess - truth).abs(), 0).double().sum(dim=1) / mask.sum(dim=1)
            row = torch.zeros_like(origin, dtype=torch.float64)
            row[measurable] = per_window
            sums[:, index] += row.sum(dim=1)
    eligible = by_roi > 0
    if not bool(eligible.any()):
        raise ValueError("S13 movie has no scored ROIs")
    average = (sums[eligible] / by_roi[eligible, None]).mean(dim=0).tolist()
    return {"nmae": dict(zip(METHODS, average, strict=True)), "scored_rois": int(eligible.sum()),
            "windows": int(by_roi.sum()), "windows_without_truth": missing}


def run(root, spec, lane):
    device, runtime = runtime_lock("B01", "cuda")
    registry = Registry.load()
    data = load_recordings(root, spec, device)
    output = root / lane
    output.mkdir(exist_ok=True)
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    write_json(output / "fit-spec.json", {"run_spec_sha256": file_sha256(root / "run-spec.json"),
               "scorer_sha256": file_sha256(Path(__file__)), "ridge": RIDGE,
               "aggregation": "Observed targets per window, then windows per ROI, ROIs per movie, movies per date and dates per strain."}, freeze=True)
    folds = {}
    for strain in sorted(spec["strains"]):
        metrics, checkpoint = output / f"{strain}.metrics.json", output / f"{strain}.pt"
        if not (metrics.is_file() and checkpoint.is_file()):
            train = [part for key, parts in data.items() if key[0] != strain for part in parts]
            center, scale = normalize(train)
            model, training_windows = fit(registry, train, center, scale, device)
            by_date = defaultdict(list)
            for (label, date, workbook, movie), sections in data.items():
                if label == strain:
                    by_date[date].append({"workbook": workbook, "native_movie": movie,
                                          **score_movie(model, sections, center, scale)})
            if set(by_date) != set(spec["strains"][strain]):
                raise ValueError(f"S13 query dates differ on the {strain} fold")
            daily = {date: {method: mean(row["nmae"][method] for row in rows) for method in METHODS} for date, rows in by_date.items()}
            points = {method: mean(row[method] for row in daily.values()) for method in METHODS}
            pending = checkpoint.with_suffix(".pt.tmp")
            torch.save(model.cpu().state_dict(), pending)
            pending.replace(checkpoint)
            write_json(metrics, {"strain": strain, "fold_nmae": points, "dates": daily, "movies": dict(by_date),
                                  "training_windows": training_windows, "training_center": float(center),
                                  "training_scale": float(scale)}, freeze=True)
        folds[strain] = read_document(metrics)["fold_nmae"]
        print(f"S13 {lane} {strain} on {runtime['cuda']['device_name']}: {folds[strain]}", flush=True)
    write_json(output / "summary.json", {"source": "S13", "task": "A1", "variant": VARIANT, "folds": folds}, freeze=True)


def verify(root, spec):
    primary, replay = (root / lane for lane in LANES)
    for name in ("summary.json", "fit-spec.json", "runtime-lock.json"):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"S13 independent replay differs in {name}")
    lock = read_document(primary / "runtime-lock.json")
    fit_spec = read_document(primary / "fit-spec.json")
    summary = read_document(primary / "summary.json")
    if (lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"] or
            fit_spec["run_spec_sha256"] != file_sha256(root / "run-spec.json") or
            fit_spec["scorer_sha256"] != file_sha256(Path(__file__)) or set(summary["folds"]) != set(spec["strains"])):
        raise ValueError("S13 replay differs from the frozen H100 candidate scope")
    counts = {}
    for strain, points in summary["folds"].items():
        name = f"{strain}.metrics.json"
        row = read_document(primary / name)
        if (row["fold_nmae"] != points or row["strain"] != strain or set(row["dates"]) != set(spec["strains"][strain]) or
                (primary / name).read_bytes() != (replay / name).read_bytes() or
                not equal_checkpoint(primary / f"{strain}.pt", replay / f"{strain}.pt")):
            raise ValueError(f"S13 replay differs on the {strain} holdout")
        counts[strain] = sum(movie["windows"] for movies in row["movies"].values() for movie in movies)
    gains = [row["persistence"] - row["B01"] for row in summary["folds"].values()]
    write_json(root / "verification.json", {**summary, "status": "h100_candidate_replays_verified", "windows": counts,
               "runtime": lock["cuda"]["device_name"], "run_spec_sha256": fit_spec["run_spec_sha256"],
               "mean_nmae": {method: mean(row[method] for row in summary["folds"].values()) for method in METHODS},
               "paired_gain_vs_persistence": {"mean": mean(gains), "sample_sd": stdev(gains), "strains_improved": sum(x > 0 for x in gains)}}, freeze=True)
    print(f"Verified S13 H100 candidate on {len(counts)} independent strain holdouts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=(*LANES, "verify"), required=True)
    args = parser.parse_args()
    spec = read_document(args.root / "run-spec.json")
    if ((spec["source"], spec["task"], spec["variant"], spec["status"], spec["history_frames"], spec["target_frames"]) !=
            ("S13", "A1", VARIANT, "candidate", HISTORY, HORIZON) or
            spec["calendar_audit_sha256"] != file_sha256(args.root / "calendar-audit.json")):
        raise ValueError("S13 expects its separately audited strain candidate")
    with (args.root / ".phase.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            verify(args.root, spec)
        else:
            run(args.root, spec, args.phase)


if __name__ == "__main__":
    main()
