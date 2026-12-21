"""Evaluate the published M01 Sfp1 trajectories with six acquisition-day holdouts."""

import argparse
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import platform

import numpy as np
import torch

from .bergen_benchmark import RIDGE, write_json
from .interfaces import (DataCard, Observation, ObservedTarget, SourceCounts, SourceFile,
                         SplitMember, TaskCard, build_prediction_request, validate_splits)
from .prefix_forecast import HISTORY, HORIZON, METHODS, METRICS, fit, normalization, score
from .registry import Registry
from .s02_benchmark import digest


SOURCE = "M01"
ORIGIN = "doi:10.7488/ds/2214"
VERSION = "Edinburgh-DataShare-2214-2018-06-05"
CONVERSION = "m01-sfp1-a1-v1"
VARIANT = "sfp1_carbon_replicates"
FEATURES = ("Sfp1_GFP_nucLoc",)
MEMBER = "fig1_sfp1_replicates.json"
FRAME_MINUTES = 2.5
REPLICATES = tuple(f"rep{i}" for i in range(1, 7))
ARCHIVE = (MEMBER, "fig2_stress_type_expts.json", "fig2_stress_type_replicates.json", "fig3_stress_level_expts.json",
           "figS1_nuclear_marker_expts.json", "figS7_rich_to_rich_expts.json", "figS19_two_colour_expts.json")


@dataclass(frozen=True)
class Recording:
    id: str
    values: np.ndarray
    times: np.ndarray
    stimulus_frame: int

    @property
    def starts(self):
        return range(0, self.values.shape[1] - HISTORY - HORIZON + 1, HORIZON)

    def eligible(self, start):
        return np.isfinite(self.values[:, start:start + HISTORY, 0]).any(axis=1)

    def spec(self):
        return {"id": self.id, "cells": len(self.values), "frames": self.values.shape[1],
                "observed_stimulus_frame": self.stimulus_frame,
                "prediction_windows": sum(int(self.eligible(start).sum()) for start in self.starts)}


@lru_cache(maxsize=1)
def load_source(manifest):
    receipt = json.loads(manifest.read_text())
    if receipt["source_id"] != SOURCE or receipt["acquisition_status"] != "acquired":
        raise ValueError("M01 requires the archived Edinburgh DataShare release")
    entries = {item["file"]: item for item in receipt["files"]}
    if set(entries) != set(ARCHIVE) or len(receipt["files"]) != len(ARCHIVE):
        raise ValueError("M01 manifest must contain the seven planned numeric source files")
    raw = manifest.parent.parent / "raw" / SOURCE
    files = []
    for name, entry in sorted(entries.items()):
        path = raw / name
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"{name} differs from the M01 acquisition receipt")
        files.append(SourceFile(entry["upstream_url"], path, entry["sha256"], "released_trajectory_archive"))
    data = json.loads((raw / MEMBER).read_text())
    if set(data) != set(REPLICATES):
        raise ValueError("M01 Fig. 1 requires exactly six released Sfp1 replicate labels")
    records = []
    for key in REPLICATES:
        group = data[key]
        times = np.asarray(group["general"]["times"], dtype=np.float64)
        values = np.asarray(group["GFP"]["nucLoc"], dtype=np.float64)
        median = np.asarray(group["GFP"]["median"], dtype=np.float64)
        max5 = np.asarray(group["GFP"]["max5"], dtype=np.float64)
        if times.shape != values.shape or median.shape != values.shape or max5.shape != values.shape:
            raise ValueError(f"inconsistent M01 cell-time matrix shapes in {key}")
        with np.errstate(divide="ignore", invalid="ignore"):
            if not np.allclose(values, max5 / median, rtol=1e-7, atol=1e-8, equal_nan=True):
                raise ValueError(f"non-framewise normalization in {key}")
        gaps = np.diff(times, axis=1)
        if not np.isfinite(times).all() or not np.all((gaps >= 2.399) & (gaps <= 2.601)):
            raise ValueError(f"unexpected M01 frame spacing in {key}")
        values[~np.isfinite(values)] = np.nan
        records.append(Recording(key, values.astype(np.float32)[..., None], times, group["general"]["origin"]))
    return tuple(files), records


def membership(records, held_out):
    if held_out not in REPLICATES:
        raise ValueError("unknown M01 acquisition-day fold")
    assignments = [SplitMember(rec.id, "test" if rec.id == held_out else "train", {"acquisition_day": rec.id})
                   for rec in records]
    validate_splits(assignments, ("acquisition_day",))
    return {member.id: member.partition for member in assignments}


class M01Adapter:
    def _read(self, manifest):
        held_out = json.loads(manifest.read_text())
        spec = json.loads((manifest.parent / "run-spec.json").read_text())
        files, records = load_source(Path(held_out["acquisition_manifest"]))
        if (spec["source"], spec["version"], spec["conversion"], spec["file_sha256"]) != (
                SOURCE, VERSION, CONVERSION, {file.local_path.name: file.sha256 for file in files}):
            raise ValueError("source or protocol differs from the frozen M01 run")
        assignment = membership(records, held_out["held_out"])
        if assignment != spec["splits"][held_out["held_out"]]:
            raise ValueError("the M01 day split differs from the frozen run")
        return files, records, assignment

    def data_card(self, manifest):
        files, records, _ = self._read(manifest)
        counts = SourceCounts(independent_experiments=6, conditions=1, samples=6, action_programs=1,
                              cells=sum(len(record.values) for record in records),
                              prediction_windows=sum(record.spec()["prediction_windows"] for record in records),
                              task_instances=1)
        return DataCard(SOURCE, ORIGIN, VERSION, CONVERSION, "CC BY 4.0", files, counts, "Saccharomyces cerevisiae",
                        {"Sfp1_GFP_nucLoc": "unitless max5 fluorescence divided by cell median fluorescence"}, "min",
                        ("acquisition_day",), "One tracked cell for each published matrix row.",
                        "Input contains only the measured trajectory prefix and mask.",
                        "Targets use released per-cell timestamps. The predictor uses 2.5-minute frame order.",
                        "Sfp1 reporter measured before and after the documented media transition.",
                        "Only framewise quantities are used. Missing target measurements are masked.",
                        ("A1",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A1", VARIANT):
            raise KeyError((task, variant))
        self._read(manifest)
        return TaskCard(task, variant, CONVERSION, "trajectory", "independent_acquisition", METRICS[0],
                        {"normalization": "training_channel_population_std", "aggregation": "window/cell/acquisition_day",
                         "clock": "nominal horizon and exact labels at released frame timestamps"},
                        FEATURES, (), (), FEATURES, "min", (HORIZON * FRAME_MINUTES,),
                        ((HISTORY - 1) * FRAME_MINUTES,), {})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        if partition not in {"train", "test"}:
            raise ValueError(f"unknown M01 partition {partition}")
        _, records, assignment = self._read(manifest)
        for record in records:
            if assignment[record.id] != partition:
                continue
            for start in record.starts:
                stop = start + HISTORY + HORIZON
                for cell in np.flatnonzero(record.eligible(start)):
                    times = tuple(map(float, record.times[cell, start:stop]))
                    history, target_times = times[:HISTORY], times[HISTORY:]
                    values = [float(value) if np.isfinite(value) else None for value in record.values[cell, start:stop, 0]]
                    cell_id = f"{record.id}/{cell}"
                    key = f"{cell_id}/{start + HISTORY - 1}"
                    observations = tuple(Observation(FEATURES[0], clock, clock, value, cell_id,
                                                     "source_missing" if value is None else None)
                                         for clock, value in zip(history, values[:HISTORY]))
                    request = build_prediction_request(key, card.target_type, history[-1], target_times,
                                                       observations, (), {}, observation_channels=FEATURES,
                                                       action_channels=(), context_keys=(), target_features=FEATURES,
                                                       history_start=history[0])
                    target = tuple((value,) for value in values[HISTORY:])
                    yield request, ObservedTarget(key, record.id, card.target_type, target_times, FEATURES,
                                                  target, pair_id=cell_id)


def adapter():
    return M01Adapter()


def run(manifest, output):
    files, records = load_source(manifest)
    registry = Registry.load()
    write_json(output / "run-spec.json", {"source": SOURCE, "task": "A1", "track": "controlled", "variant": VARIANT,
               "version": VERSION, "conversion": CONVERSION, "file_sha256": {f.local_path.name: f.sha256 for f in files},
               "benchmark_member": MEMBER, "features": FEATURES, "nominal_frame_minutes": FRAME_MINUTES,
               "observed_gap_bounds_minutes": [2.399, 2.601], "history_frames": HISTORY, "horizon_frames": HORIZON,
               "stride_frames": HORIZON, "method_settings": registry.method_runtimes["methods"]["B01"]["settings"],
               "ridge": RIDGE, "methods": METHODS, "metrics": METRICS, "observation_rule": "framewise nucLoc prefix",
               "visible_action_channels": [], "visible_context_keys": [],
               "scoring": "same-cell frame-index prediction at released times; macro over windows, cells and days",
               "records": [record.spec() for record in records],
               "splits": {key: membership(records, key) for key in REPLICATES}}, freeze=True)
    summary = {}
    for fold, test in enumerate(records, start=1):
        write_json(output / f"fold-{fold}.json", {"held_out": test.id, "acquisition_manifest": str(manifest)}, freeze=True)
        train = [record for record in records if record.id != test.id]
        center, scale = normalization(train)
        model = registry.initialize_trajectory("B01", observations=1, actions=0, outputs=1).eval()
        fit(model, train, center, scale)
        result = score(test, model, center, scale, frame_minutes=FRAME_MINUTES)
        summary[str(fold)] = {method: result["methods"][method][METRICS[0]] for method in METHODS}
        write_json(output / f"fold-{fold}.metrics.json", {"fold": fold, "held_out": test.id, **result,
                   "train_center": center.tolist(), "train_scale": scale.tolist()})
        pending = output / f"B01.fold-{fold}.pt.tmp"
        torch.save({"method": "B01", "fold": fold, "state_dict": model.state_dict(), "feature_center": center.tolist(),
                    "feature_scale": scale.tolist()}, pending)
        pending.replace(output / f"B01.fold-{fold}.pt")
        print(f"{SOURCE} fold {fold}", summary[str(fold)], flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "A1", "variant": VARIANT, "folds": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    torch.set_num_threads(1)
    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(options.output / "runtime-lock.json", {"python": platform.python_version(), "device": "cpu",
                   "torch_threads": torch.get_num_threads(), "packages": {"torch": str(torch.__version__),
                   "numpy": np.__version__}}, freeze=True)
        run(options.manifest.resolve(), options.output)


if __name__ == "__main__":
    main()
