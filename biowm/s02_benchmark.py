"""Controlled A1 replay of all binary light-pulse recordings in S02 v1.1."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import re
from statistics import mean
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from .bergen_benchmark import RIDGE, reference_forecast, write_json
from .interfaces import (Action, DataCard, Observation, ObservedTarget, SourceCounts, SourceFile,
                         SplitMember, TaskCard, build_prediction_request, validate_splits)
from .registry import Registry
from .trajectory_models import ForecastWindow

FEATURE = "nuc_ERKKTR_intensity_mean_normalized_with_image"
VERSION = "Zenodo-7808385-v1.1"
VARIANT = "binary_encoding"
CONVERSION = "s02-binary-a1-v1"
COLUMNS = ["track_id", "time_in_minutes", "is_light_pulse", FEATURE]
HISTORY = 15
HORIZON = 15
FILE_NAME = re.compile(r"binary_rep(\d+)_pos(\d+)_period(\d+)\.csv")
METHODS = ("mean", "persistence", "linear_trend", "B01")


@dataclass(frozen=True)
class Recording:
    member: str
    replicate: int
    position: int
    period: int
    minutes: np.ndarray
    pulses: np.ndarray
    cells: np.ndarray
    ratios: np.ndarray

    @property
    def program(self):
        return hashlib.sha256(self.minutes.astype("<i4").tobytes() + self.pulses.astype("u1").tobytes()).hexdigest()

    @property
    def file_id(self):
        return Path(self.member).stem

    @property
    def starts(self):
        return range(0, len(self.minutes) - HISTORY - HORIZON + 1, HORIZON)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_recording(pair):
    archive, member = pair
    match = FILE_NAME.fullmatch(Path(member).name)
    if not match:
        raise ValueError(f"unrecognized S02 grouping keys {member}")
    rep, position, period = map(int, match.groups())
    with ZipFile(archive) as book, book.open(member) as stream:
        table = pd.read_csv(stream, usecols=COLUMNS, dtype={"track_id": "int32", "time_in_minutes": "int32",
                            "is_light_pulse": "int8", FEATURE: "float32"})
    if table.duplicated(["track_id", "time_in_minutes"]).any():
        raise ValueError(f"duplicate cell-minute observations {member}")
    by_minute = table.groupby("time_in_minutes")["is_light_pulse"]
    pulses = by_minute.first()
    minutes = pulses.index.to_numpy(dtype=np.int32)
    if not np.all(np.diff(minutes) == 1) or not np.all(by_minute.nunique().to_numpy() == 1):
        raise ValueError(f"incomplete or conflicting treatment clock {member}")
    matrix = table.pivot(index="track_id", columns="time_in_minutes", values=FEATURE)
    values = matrix.reindex(columns=minutes).to_numpy(dtype=np.float32, copy=True)
    values[~np.isfinite(values)] = np.nan
    schedule = pulses.to_numpy(dtype=np.int8)
    if not np.isin(schedule, [0, 1]).all() or values.shape[1] < HISTORY + HORIZON:
        raise ValueError(f"invalid pulses or movie length {member}")
    return Recording(member, rep, position, period, minutes, schedule, matrix.index.to_numpy(), values)


def acquired_archive(manifest):
    receipt = json.loads(manifest.read_text(encoding="utf-8"))
    if receipt.get("source_id") != "S02" or receipt.get("acquisition_status") != "acquired" or len(receipt["files"]) != 1:
        raise ValueError("S02 requires the acquired full Zenodo v1.1 archive")
    entry, = receipt["files"]
    archive = Path(entry["path"])
    if archive.stat().st_size != entry["bytes"] or digest(archive) != entry["sha256"]:
        raise ValueError("S02 archive SHA-256 mismatch")
    return archive, entry


def load_acquired(manifest, workers):
    archive, entry = acquired_archive(manifest)
    with ZipFile(archive) as book:
        members = sorted(name for name in book.namelist() if "/binary_encoding/" in name and name.endswith(".csv"))
    if len(members) != 66 or len(set(members)) != 66:
        raise ValueError("the S02 binary protocol must contain all 66 published recordings")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fields = list(pool.map(read_recording, ((archive, name) for name in members)))
    return fields, entry


def recording_spec(field):
    return {"member": field.member, "replicate": field.replicate, "position": field.position,
            "period_min": field.period, "program_sha256": field.program, "cell_tracks": len(field.cells),
            "start_minute": int(field.minutes[0]), "frames": len(field.minutes),
            "windows": len(field.cells) * len(field.starts), "missing_observations": int(np.isnan(field.ratios).sum())}


class S02Adapter:
    @staticmethod
    @lru_cache(maxsize=5)
    def read_fold(manifest):
        fold = json.loads(manifest.read_text(encoding="utf-8"))
        spec = json.loads(Path(fold["run_spec"]).read_text(encoding="utf-8"))
        archive, entry = acquired_archive(Path(fold["acquisition_manifest"]))
        if (spec["source"], spec["version"], spec["variant"], spec["archive_sha256"]) != (
            "S02", VERSION, VARIANT, entry["sha256"]
        ):
            raise ValueError("S02 source differs from the frozen binary protocol")
        expected = {Path(f["member"]).stem: "test" if f["replicate"] == fold["fold"] else "train" for f in spec["files"]}
        actual = spec["splits"][str(fold["fold"])]
        if expected != actual or len(expected) != 66:
            raise ValueError("S02 field membership differs from the frozen replicate holdout")
        validate_splits([SplitMember(Path(f["member"]).stem, expected[Path(f["member"]).stem],
                                    {"replicate": str(f["replicate"]), "field": f["member"]})
                         for f in spec["files"]], ("replicate", "field"))
        return archive, entry, spec, actual

    def data_card(self, manifest):
        archive, entry, spec, _ = self.read_fold(manifest)
        fields = spec["files"]
        counts = SourceCounts(independent_experiments=len(spec["splits"]), cells=sum(f["cell_tracks"] for f in fields),
                              samples=len(fields), prediction_windows=sum(f["windows"] for f in fields),
                              action_programs=len({f["program_sha256"] for f in fields}),
                              conditions=len({f["period_min"] for f in fields}), task_instances=1)
        raw = SourceFile(entry["upstream_url"], archive, entry["sha256"], "published_source_archive")
        return DataCard("S02", "doi:10.5281/zenodo.7808385", VERSION, CONVERSION, "CC BY 4.0", (raw,), counts,
                        "Homo sapiens", {FEATURE: "unitless ERK-KTR reporter proxy"}, "min", ("replicate", "field"),
                        "same microscopy track across frames", "Preset binary light-pulse slots are visible at the origin.",
                        "One minute between frames with 15 input observations and 15 forecast observations.",
                        "MCF10A optoFGFR reporter, with the source period label held as metadata.",
                        "Missing observations are masked. Entire replicate labels are held out. Programs may recur.",
                        ("A1",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A1", VARIANT):
            raise KeyError((task, variant))
        self.read_fold(manifest)
        return TaskCard(task, variant, CONVERSION, "trajectory", "independent_acquisition", "normalized_mae",
                        {"scale": "training_channel_population_std", "aggregation": "window/cell/field/replicate"},
                        (FEATURE,), (), ("light_pulse",), (FEATURE,), "min", (15.0,), (14.0,), {})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        if partition not in {"train", "test"}:
            raise ValueError(f"unexpected S02 split: {partition}")
        archive, _, spec, assignment = self.read_fold(manifest)
        for row in spec["files"]:
            if assignment[Path(row["member"]).stem] != partition:
                continue
            field = read_recording((archive, row["member"]))
            if recording_spec(field) != row:
                raise ValueError(f"S02 recording differs from its frozen field: {field.file_id}")
            for first in field.starts:
                middle, last = first + HISTORY, first + HISTORY + HORIZON
                history = tuple(map(float, field.minutes[first:middle]))
                future = tuple(map(float, field.minutes[middle:last]))
                actions = tuple(Action("light_pulse", float(t), float(t + 1), 1, float(t), scheduled_at=history[0])
                                for t, pulse in zip(field.minutes[first:last], field.pulses[first:last]) if pulse)
                for i, cell in enumerate(field.cells):
                    cell_id = f"{field.file_id}:{cell}"
                    key = f"{cell_id}:{int(history[-1])}"
                    prefix = tuple(Observation(FEATURE, stamp, stamp, float(value) if np.isfinite(value) else None,
                                               cell_id, None if np.isfinite(value) else "source_missing")
                                   for stamp, value in zip(history, field.ratios[i, first:middle]))
                    request = build_prediction_request(key, card.target_type, history[-1], future, prefix, actions, {},
                                                       observation_channels=card.observation_channels,
                                                       action_channels=card.action_channels, context_keys=card.context_keys,
                                                       target_features=card.target_features, history_start=history[0])
                    observed = tuple((float(value) if np.isfinite(value) else None,) for value in field.ratios[i, middle:last])
                    yield request, ObservedTarget(key, f"rep{field.replicate}", card.target_type, future,
                                                  card.target_features, observed, pair_id=cell_id)


def adapter():
    return S02Adapter()


def fit_scale(train):
    moment = np.zeros(3)
    for field in train:
        finite = field.ratios[np.isfinite(field.ratios)].astype(np.float64)
        moment += [len(finite), finite.sum(), np.square(finite).sum()]
    count, total, squares = moment
    center = total / count
    scale = np.sqrt(squares / count - center ** 2)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("training-only normalization requires measurable variation")
    return float(center), float(scale)


def fit_arx(model, train, center, scale):
    width = model.readout.in_features + 1
    gram = np.eye(width) * RIDGE
    gram[-1, -1] = 0
    rhs = np.zeros(width)
    labels = 0
    for field in train:
        z = (field.ratios.astype(np.float64) - center) / scale
        history = np.lib.stride_tricks.sliding_window_view(z, model.lags + 1, axis=1)
        mask = np.isfinite(history[..., :-1])
        next_observed = np.isfinite(history[..., -1])
        signal = np.where(mask, history[..., :-1], 0)
        past = np.stack([signal, mask], axis=-1).reshape(*signal.shape[:2], 2 * model.lags)
        plan = np.broadcast_to(field.pulses[model.lags:][None, :, None], (*signal.shape[:2], 1))
        x = np.concatenate([past, plan, np.ones_like(plan)], axis=-1)[next_observed]
        y = history[..., -1][next_observed]
        gram += x.T @ x
        rhs += x.T @ y
        labels += len(y)
    beta = np.linalg.solve(gram, rhs)
    with torch.no_grad():
        model.readout.weight.copy_(torch.tensor(beta[None, :-1]))
        model.readout.bias.copy_(torch.tensor(beta[-1:]))
    return labels


def summarize_errors(errors):
    finite = np.isfinite(errors)
    count = finite.sum(axis=-1)
    window = np.divide(np.nansum(np.abs(errors), axis=-1), count, out=np.full(count.shape, np.nan), where=count > 0)
    cell_count = np.isfinite(window).sum(axis=0)
    cell = np.divide(np.nansum(window, axis=0), cell_count, out=np.full(cell_count.shape, np.nan), where=cell_count > 0)
    return {"nmae": float(np.nanmean(cell)), "valid_cells": int(np.isfinite(cell).sum()),
            "scored_windows": int((count > 0).sum()), "scored_timepoints": int(finite.sum()),
            "per_minute_nmae": np.nanmean(np.abs(errors), axis=(0, 1)).tolist(),
            "per_minute_nrmse": np.sqrt(np.nanmean(np.square(errors), axis=(0, 1))).tolist()}


def field_windows(field, center, scale):
    z = (field.ratios - center) / scale
    histories = np.stack([z[:, i:i + HISTORY] for i in field.starts])
    targets = np.stack([z[:, i + HISTORY:i + HISTORY + HORIZON] for i in field.starts])
    schedules = np.stack([field.pulses[i:i + HISTORY + HORIZON] for i in field.starts])
    repeated = np.repeat(schedules[:, None, :, None], len(z), axis=1).astype(np.float32)
    obs = torch.as_tensor(histories.reshape(-1, HISTORY, 1), dtype=torch.float32)
    window = ForecastWindow(obs, obs.isfinite(), torch.from_numpy(repeated.reshape(-1, HISTORY + HORIZON, 1)),
                            torch.arange(HISTORY + HORIZON, dtype=torch.float32))
    window.validate(fixed_step=True)
    return window, targets


def score_field(field, model, center, scale):
    window, targets = field_windows(field, center, scale)
    output = {}
    for method in METHODS:
        if method == "B01":
            with torch.inference_mode():
                prediction = np.concatenate([model(ForecastWindow(window.observations[idx], window.observed[idx],
                     window.actions[idx], window.times))["point"].numpy()
                     for idx in torch.arange(len(window.observations)).split(4096)])
        else:
            prediction = reference_forecast(method, window)
        point = prediction.reshape(targets.shape)
        if not np.isfinite(point).all():
            raise ValueError(f"nonfinite forecast in {field.member}")
        output[method] = summarize_errors(point - targets)
    return output


def run(manifest, output, workers):
    registry = Registry.load()
    registry.validate()
    fields, origin = load_acquired(manifest, workers)
    replicate_ids = sorted({f.replicate for f in fields})
    if replicate_ids != [1, 2, 3, 4, 5]:
        raise ValueError("S02 must contain the five labelled replicate blocks")
    freeze = {"source": "S02", "version": VERSION, "task": "A1", "track": "controlled",
              "variant": VARIANT, "archive_sha256": origin["sha256"], "history_frames": HISTORY,
              "horizon_minutes": HORIZON, "forecast_stride_minutes": HORIZON, "feature": FEATURE,
              "action": "recorded 0/1 preset light schedule, including known future slots",
              "split_axis": "independent_acquisition", "holdout": "one complete replicate label against the other four",
              "methods": list(METHODS), "arx_ridge": RIDGE,
              "files": [recording_spec(f) for f in fields]}
    splits = {}
    for fold in replicate_ids:
        split = [SplitMember(f.file_id, "test" if f.replicate == fold else "train",
                             {"replicate": str(f.replicate), "field": f.file_id}) for f in fields]
        validate_splits(split, ("replicate", "field"))
        splits[str(fold)] = {x.id: x.partition for x in split}
    freeze["splits"] = splits
    write_json(output / "run-spec.json", freeze, freeze=True)
    for fold in replicate_ids:
        write_json(output / f"dataset-fold-{fold}.json", {"fold": fold, "run_spec": str((output / "run-spec.json").resolve()),
                   "acquisition_manifest": str(manifest.resolve())}, freeze=True)
    by_method = defaultdict(list)
    scored_windows = 0
    scored_timepoints = 0
    for fold in replicate_ids:
        train = [f for f in fields if f.replicate != fold]
        held_out = [f for f in fields if f.replicate == fold]
        center, scale = fit_scale(train)
        model = registry.initialize_trajectory("B01", observations=1, actions=1, outputs=1).eval()
        train_labels = fit_arx(model, train, center, scale)
        metrics = {f.file_id: score_field(f, model, center, scale) for f in held_out}
        result = {mid: mean(m[mid]["nmae"] for m in metrics.values()) for mid in METHODS}
        scored_windows += sum(m["B01"]["scored_windows"] for m in metrics.values())
        scored_timepoints += sum(m["B01"]["scored_timepoints"] for m in metrics.values())
        for mid, value in result.items():
            by_method[mid].append(value)
        write_json(output / f"fold-{fold}.metrics.json", {"fold": fold, "field_scores": metrics,
                   "within_replicate_macro_nmae": result, "train_fields": len(train), "test_fields": len(held_out),
                   "train_arx_labels": train_labels, "train_center": center, "train_scale": scale,
                   "repeated_programs_across_split": sorted({f.program for f in train} & {f.program for f in held_out})})
        checkpoint = output / f"B01.fold-{fold}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": model.state_dict(), "method": "B01", "feature_center": center,
                    "feature_scale": scale, "fold": fold}, temporary)
        temporary.replace(checkpoint)
        print("fold", fold, "fields", len(held_out), result, flush=True)
    total_windows = sum(len(f.cells) * len(f.starts) for f in fields)
    write_json(output / "summary.json", {"source": "S02", "task": "A1", "variant": "binary_encoding",
               "replicate_blocks": len(replicate_ids), "recordings": len(fields),
               "cell_track_records": sum(len(f.cells) for f in fields),
               "prediction_windows": total_windows, "scored_windows": scored_windows,
               "windows_without_truth": total_windows - scored_windows, "scored_timepoints": scored_timepoints,
               "methods": {m: {"source_macro_nmae": mean(values), "replicate_nmae": values}
                           for m, values in by_method.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(args.output / "runtime-lock.json", {"python": platform.python_version(), "device": "cpu",
                   "torch_threads": torch.get_num_threads(), "read_workers": args.workers,
                   "packages": {"torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__}},
                   freeze=True)
        run(args.manifest, args.output, args.workers)


if __name__ == "__main__":
    main()
