"""Freeze and score same-cell prefixes with entire acquisition groups held out."""

import argparse
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import platform
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import RIDGE, write_json
from .interfaces import (DataCard, Observation, ObservedTarget, SourceCounts, SourceFile,
                         SplitMember, TaskCard, build_prediction_request, validate_splits)
from .prefix_forecast import HISTORY, HORIZON, METHODS, METRICS, fit, normalization, score
from .registry import Registry
from .s02_benchmark import digest


@dataclass(frozen=True)
class Acquisition:
    id: str
    cell_ids: tuple
    first_minute: float
    values: np.ndarray

    @property
    def starts(self):
        return range(0, self.values.shape[1] - HISTORY - HORIZON + 1, HORIZON)

    def eligible(self, start):
        return np.isfinite(self.values[:, start + HISTORY - 1]).all(axis=1)

    def spec(self):
        return {"id": self.id, "first_minute": self.first_minute, "frames": self.values.shape[1],
                "cells": len(self.cell_ids),
                "prediction_windows": sum(int(self.eligible(start).sum()) for start in self.starts)}


def checked_files(manifest, source, expected):
    doc = json.loads(manifest.read_text())
    if doc["source_id"] != source or doc["acquisition_status"] != "acquired":
        raise ValueError(f"{source} requires the complete archived release")
    files = {record["file"]: record for record in doc["files"]}
    if set(files) != set(expected) or len(files) != len(doc["files"]):
        raise ValueError(f"unexpected acquisition file list for {source}")
    for name, entry in sorted(files.items()):
        path = manifest.parent.parent / "raw" / source / name
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"{name} differs from the {source} acquisition receipt")
        yield SourceFile(entry["upstream_url"], path, entry["sha256"], "published_source_archive")


class GroupedPrefix:
    def assignments(self, groups):
        names = sorted(group.id for group in groups)
        if len(set(names)) != len(names) or len(names) < self.folds:
            raise ValueError(f"invalid acquisition groups for {self.source}")
        assignments = {}
        for fold in range(self.folds):
            held_out = names[fold::self.folds]
            members = [SplitMember(name, "test" if name in held_out else "train", {"acquisition": name})
                       for name in names]
            validate_splits(members, ("acquisition",))
            assignments[str(fold + 1)] = {member.id: member.partition for member in members}
        return assignments

    @lru_cache(maxsize=6)
    def read(self, manifest):
        data = json.loads(manifest.read_text())
        frozen = json.loads((manifest.parent / "run-spec.json").read_text())
        files, groups, audit = self.load(Path(data["acquisition_manifest"]))
        hashes = {file.local_path.name: file.sha256 for file in files}
        if (frozen["source"], frozen["version"], frozen["conversion"], frozen["file_sha256"]) != (
                self.source, self.version, self.conversion, hashes):
            raise ValueError(f"source or conversion differs from the frozen {self.source} run")
        key = str(data["fold"])
        assigned = self.assignments(groups)[key]
        if frozen["splits"][key] != assigned:
            raise ValueError(f"acquisition membership differs from {self.source} fold {key}")
        return files, groups, audit, assigned

    def data_card(self, manifest):
        files, groups, audit, _ = self.read(manifest)
        data = [group.spec() for group in groups]
        counts = SourceCounts(independent_experiments=len(groups), conditions=audit.get("conditions"),
                              samples=audit.get("samples", len(groups)), cells=sum(row["cells"] for row in data),
                              paired_cells=audit.get("paired_cells"),
                              prediction_windows=sum(row["prediction_windows"] for row in data), task_instances=1)
        return DataCard(self.source, self.origin, self.version, self.conversion, self.license, files, counts,
                        self.species, dict(zip(self.features, self.units)), "min", ("acquisition",),
                        "A stable tracked cell within one acquisition group.", "Only the observed prefix is visible.",
                        f"One frame every {self.frame_minutes:g} minutes.", self.scope,
                        "All reporter channels must be measured at the prediction origin. Missing labels are masked.",
                        ("A1",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A1", self.variant):
            raise KeyError((task, variant))
        self.read(manifest)
        return TaskCard(task, variant, self.conversion, "trajectory", "independent_acquisition", METRICS[0],
                        {"normalization": "training_channel_population_std", "aggregation": "window/cell/acquisition"},
                        self.features, (), (), self.features, "min", (HORIZON * self.frame_minutes,),
                        ((HISTORY - 1) * self.frame_minutes,), {})

    def examples(self, manifest, task, variant, partition):
        self.task_card(manifest, task, variant)
        if partition not in {"train", "test"}:
            raise ValueError(f"unknown {self.source} partition {partition}")
        _, groups, _, assignments = self.read(manifest)
        for group in groups:
            if assignments[group.id] != partition:
                continue
            for start in group.starts:
                stop = start + HISTORY + HORIZON
                clock = tuple(group.first_minute + i * self.frame_minutes for i in range(start, stop))
                history, future = clock[:HISTORY], clock[HISTORY:]
                for cell in np.flatnonzero(group.eligible(start)):
                    values = tuple(tuple(float(val) if np.isfinite(val) else None for val in frame)
                                   for frame in group.values[cell, start:stop])
                    cell_id = f"{group.id}/{group.cell_ids[cell]}"
                    key = f"{cell_id}/{start + HISTORY - 1}"
                    observations = tuple(Observation(channel, t, t, val, cell_id,
                                                     "source_missing" if val is None else None)
                                         for t, row in zip(history, values[:HISTORY])
                                         for channel, val in zip(self.features, row))
                    request = build_prediction_request(key, "trajectory", history[-1], future, observations, (), {},
                                                       observation_channels=self.features, action_channels=(),
                                                       context_keys=(), target_features=self.features, history_start=history[0])
                    yield request, ObservedTarget(key, group.id, "trajectory", future, self.features,
                                                  values[HISTORY:], pair_id=cell_id)


def run(adapter, manifest, output):
    files, groups, audit = adapter.load(manifest)
    extracts = [group.spec() for group in groups]
    assignments = adapter.assignments(groups)
    registry = Registry.load()
    write_json(output / "run-spec.json", {"source": adapter.source, "task": "A1", "track": "controlled",
               "variant": adapter.variant, "version": adapter.version, "conversion": adapter.conversion,
               "file_sha256": {file.local_path.name: file.sha256 for file in files},
               "license": adapter.license, "features": adapter.features, "frame_minutes": adapter.frame_minutes,
               "history_frames": HISTORY, "horizon_frames": HORIZON, "stride_frames": HORIZON, "ridge": RIDGE,
               "method_settings": registry.method_runtimes["methods"]["B01"]["settings"],
               "methods": METHODS, "metrics": METRICS, "observation_rule": getattr(
                   adapter, "observation_rule", "reporters present at forecast origin"),
               "visible_action_channels": [], "visible_context_keys": [], "measurements": extracts, "audit": audit,
               "splits": assignments}, freeze=True)
    summary = {}
    for fold, assigned in assignments.items():
        write_json(output / f"fold-{fold}.json", {"fold": int(fold), "acquisition_manifest": str(manifest)}, freeze=True)
        train = [group for group in groups if assigned[group.id] == "train"]
        test = [group for group in groups if assigned[group.id] == "test"]
        center, scale = normalization(train)
        width = len(adapter.features)
        model = registry.initialize_trajectory("B01", observations=width, actions=0, outputs=width).eval()
        fit(model, train, center, scale)
        scores = {group.id: score(group, model, center, scale, frame_minutes=adapter.frame_minutes) for group in test}
        summary[fold] = {method: mean(result["methods"][method][METRICS[0]] for result in scores.values())
                         for method in METHODS}
        write_json(output / f"fold-{fold}.metrics.json", {"fold": int(fold), "acquisition_scores": scores,
                   "fold_nmae": summary[fold], "train_center": center.tolist(), "train_scale": scale.tolist()})
        pending = output / f"B01.fold-{fold}.pt.tmp"
        torch.save({"method": "B01", "fold": int(fold), "state_dict": model.state_dict(), "feature_center": center.tolist(),
                    "feature_scale": scale.tolist()}, pending)
        pending.replace(output / f"B01.fold-{fold}.pt")
        print(adapter.source, "fold", fold, summary[fold], flush=True)
    write_json(output / "summary.json", {"source": adapter.source, "task": "A1", "variant": adapter.variant,
                                        "folds": summary})


def main(adapter):
    parser = argparse.ArgumentParser(description=f"Run the frozen {adapter.source} acquisition-held-out benchmark")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    torch.set_num_threads(1)
    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        packages = {"torch": str(torch.__version__), "numpy": np.__version__, **adapter.parser_packages}
        write_json(options.output / "runtime-lock.json", {"python": platform.python_version(), "device": "cpu",
                   "torch_threads": torch.get_num_threads(), "packages": packages}, freeze=True)
        run(adapter, options.manifest.resolve(), options.output)
