"""Evaluate same-cell forecasting on the released S05 reporter trajectories."""

import argparse
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import json
from pathlib import Path, PureWindowsPath
import platform
from statistics import mean

import h5py
import numpy as np
import torch

from .bergen_benchmark import RIDGE, write_json
from .interfaces import (DataCard, Observation, ObservedTarget, SourceCounts, SourceFile,
                         SplitMember, TaskCard, build_prediction_request, validate_splits)
from .registry import Registry
from .s02_benchmark import digest
from .prefix_forecast import FRAME_MINUTES, HISTORY, HORIZON, METHODS, METRICS, fit, normalization, score


SOURCE = "S05"
ORIGIN = "doi:10.5281/zenodo.8274567"
VERSION = "Zenodo-8274567-v1.0.0"
CONVERSION = "s05-a1-prefix-v1"
VARIANT = "two_channels_same_cell"
FEATURES = ("KTR_ratio1", "NFkBdim_Ratio")
FOLDS = (1, 2)


@dataclass(frozen=True)
class Well:
    id: int
    replicate: str
    acquisition: str
    dose: str
    values: np.ndarray

    @property
    def starts(self):
        return range(0, self.values.shape[1] - HISTORY - HORIZON + 1, HORIZON)

    def eligible(self, start):
        return np.isfinite(self.values[:, start:start + HISTORY]).any(axis=1).all(axis=1)

    def spec(self):
        return {"id": self.id, "replicate": self.replicate, "acquisition": self.acquisition, "dose_label": self.dose,
                "cells": len(self.values), "frames": self.values.shape[1],
                "paired_cells": int(np.isfinite(self.values).any(axis=1).all(axis=1).sum()),
                "prediction_windows": sum(int(self.eligible(start).sum()) for start in self.starts)}


def matlab_text(dataset):
    return "".join(chr(int(code)) for code in dataset[:].ravel())


@lru_cache(maxsize=1)
def load_source(manifest):
    receipt = json.loads(manifest.read_text())
    if receipt["source_id"] != SOURCE or receipt["acquisition_status"] != "acquired":
        raise ValueError("S05 requires the full Zenodo trajectory archive")
    entry, = receipt["files"]
    if entry["file"] != "AllDataSets.mat":
        raise ValueError("unexpected S05 file")
    archive = manifest.parent.parent / "raw" / SOURCE / entry["file"]
    if archive.stat().st_size != entry["bytes"] or digest(archive) != entry["sha256"]:
        raise ValueError("the S05 archive differs from its acquisition manifest")
    wells = []
    with h5py.File(archive, "r") as mat:
        root = mat["DataSets"]
        for row, label_ref in enumerate(root["RepNames"][:, 0]):
            replicate = matlab_text(mat[label_ref])
            group = mat[root["Data"][row, 0]]
            ids = mat[root["RepIDs"][row, 0]][:, 0]
            for well_id, measure_ref, info_ref in zip(ids, group["measure"][:, 0], group["info"][:, 0], strict=True):
                measure, info = mat[measure_ref], mat[info_ref]
                parameters = info["parameters"]
                if isinstance(parameters, h5py.Dataset):
                    parameters = mat[parameters[0, 0]]
                matrices = [measure[feature][:].T for feature in FEATURES]
                values = np.stack(matrices, axis=-1).astype(np.float32)
                frame_numbers = parameters["TimeRange"][:].ravel()
                if (not np.array_equal(frame_numbers, np.arange(1, values.shape[1] + 1))
                        or np.asarray(parameters["FramesPerHour"]).item() != 60 / FRAME_MINUTES):
                    raise ValueError(f"unexpected S05 frame clock in well {well_id}")
                image_path = PureWindowsPath(matlab_text(info["ImageDirectory"]))
                acquisition = image_path.parent.name if image_path.name.lower() == "export" else image_path.name
                dose = matlab_text(mat[info["dose"][0, 0]])
                values[~np.isfinite(values)] = np.nan
                wells.append(Well(int(well_id), replicate, acquisition, dose, values))
    expected = {f"{stimulus}_R{fold}" for stimulus in ("LPS", "TNF", "P3C4", "CpG") for fold in FOLDS}
    if (len(wells) != 48 or len({well.id for well in wells}) != 48 or {well.replicate for well in wells} != expected
            or len({well.acquisition for well in wells}) != 8):
        raise ValueError("the S05 archive must contain eight acquisition groups and 48 distinct wells")
    for group in expected:
        members = [well for well in wells if well.replicate == group]
        if len({well.acquisition for well in members}) != 1 or len({well.dose for well in members}) != 6:
            raise ValueError(f"incorrect well or dose grouping in {group}")
    return SourceFile(entry["upstream_url"], archive, entry["sha256"], "published_trajectory_archive"), wells


def membership(wells, fold):
    if fold not in FOLDS:
        raise ValueError("unknown S05 biological replicate fold")
    groups = [SplitMember(str(well.id), "test" if well.replicate.endswith(f"_R{fold}") else "train",
                          {"replicate": well.replicate, "acquisition": well.acquisition, "well": str(well.id)})
              for well in wells]
    validate_splits(groups, ("replicate", "acquisition", "well"))
    return {group.id: group.partition for group in groups}


class S05Adapter:
    def _read(self, manifest):
        fold = json.loads(manifest.read_text())
        spec = json.loads((manifest.parent / "run-spec.json").read_text())
        archive, wells = load_source(Path(fold["acquisition_manifest"]))
        if (spec["source"], spec["version"], spec["conversion"], spec["archive_sha256"]) != (
                SOURCE, VERSION, CONVERSION, archive.sha256):
            raise ValueError("source or protocol differs from the frozen S05 run")
        assignment = membership(wells, fold["fold"])
        if assignment != spec["splits"][str(fold["fold"])]:
            raise ValueError("the S05 acquisition splits differ from the frozen run")
        return archive, wells, assignment

    def data_card(self, manifest):
        archive, wells, _ = self._read(manifest)
        records = [well.spec() for well in wells]
        counts = SourceCounts(independent_experiments=8, conditions=24, samples=len(wells),
                              cells=sum(row["cells"] for row in records),
                              paired_cells=sum(row["paired_cells"] for row in records),
                              prediction_windows=sum(row["prediction_windows"] for row in records), task_instances=1)
        return DataCard(SOURCE, ORIGIN, VERSION, CONVERSION, Registry.load().by_source[SOURCE]["license"], (archive,),
                        counts, "Mus musculus", dict.fromkeys(FEATURES, "raw reporter ratio"), "min",
                        ("replicate", "acquisition", "well"), "Shared tracked-cell column in each released well.",
                        "Acquisition-relative forecasting with two observed reporter prefixes.",
                        "Five minutes per frame. The first acquired frame defines minute zero.",
                        "Immortalized macrophage reporter cells. Dose labels are retained for provenance.",
                        "Missing measurements are masked. The source's full-trajectory filtering flags are unused.",
                        ("A1",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A1", VARIANT):
            raise KeyError((task, variant))
        self._read(manifest)
        return TaskCard(task, variant, CONVERSION, "trajectory", "independent_acquisition", METRICS[0],
                        {"normalization": "training_channel_population_std", "aggregation": "window/cell/well/acquisition"},
                        FEATURES, (), (), FEATURES, "min", (HORIZON * FRAME_MINUTES,),
                        ((HISTORY - 1) * FRAME_MINUTES,), {})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        if partition not in {"train", "test"}:
            raise ValueError(f"unknown S05 partition {partition}")
        _, wells, assignment = self._read(manifest)
        for well in wells:
            if assignment[str(well.id)] != partition:
                continue
            for start in well.starts:
                middle = start + HISTORY
                times = tuple(float(frame * FRAME_MINUTES) for frame in range(start, middle + HORIZON))
                history, target_times = times[:HISTORY], times[HISTORY:]
                for cell in np.flatnonzero(well.eligible(start)):
                    cell_id = f"{well.id}/{cell}"
                    key = f"{cell_id}/{int(history[-1])}"
                    trace = well.values[cell, start:middle + HORIZON]
                    values = tuple(tuple(float(item) if np.isfinite(item) else None for item in row) for row in trace)
                    observations = tuple(Observation(feature, clock, clock, value, cell_id,
                                                     "source_missing" if value is None else None)
                                         for clock, row in zip(history, values[:HISTORY])
                                         for feature, value in zip(FEATURES, row))
                    request = build_prediction_request(key, card.target_type, history[-1], target_times,
                                                       observations, (), {}, observation_channels=FEATURES,
                                                       action_channels=(), context_keys=(), target_features=FEATURES,
                                                       history_start=history[0])
                    yield request, ObservedTarget(key, well.replicate, card.target_type, target_times, FEATURES,
                                                  values[HISTORY:], pair_id=cell_id)


def adapter():
    return S05Adapter()


def acquisition_scores(wells, scores, methods):
    by_acquisition = {}
    for replicate in sorted({well.replicate for well in wells}):
        selected = [scores[well.id]["methods"] for well in wells if well.replicate == replicate]
        by_acquisition[replicate] = {method: {metric: mean(row[method][metric] for row in selected)
                                              for metric in METRICS} for method in methods}
    return by_acquisition


def run(manifest, output):
    archive, wells = load_source(manifest)
    registry = Registry.load()
    write_json(output / "run-spec.json", {"source": SOURCE, "task": "A1", "track": "controlled", "variant": VARIANT,
               "version": VERSION, "conversion": CONVERSION, "archive_sha256": archive.sha256, "features": FEATURES,
               "frame_minutes": FRAME_MINUTES, "history_frames": HISTORY, "horizon_frames": HORIZON,
               "stride_frames": HORIZON, "method_settings": registry.method_runtimes["methods"]["B01"]["settings"],
               "ridge": RIDGE, "methods": METHODS, "metrics": METRICS, "observation_rule": "finite raw ratios in prefix",
               "visible_action_channels": [], "visible_context_keys": [], "source_filter": "no whole-track QC filter",
               "scoring": "train-only scale; macro over windows, cells, wells and acquisition groups",
               "wells": [well.spec() for well in wells], "splits": {str(fold): membership(wells, fold) for fold in FOLDS}},
               freeze=True)
    summary = {}
    for fold in FOLDS:
        assignment = membership(wells, fold)
        write_json(output / f"fold-{fold}.json", {"fold": fold, "acquisition_manifest": str(manifest)}, freeze=True)
        training = [well for well in wells if assignment[str(well.id)] == "train"]
        test = [well for well in wells if assignment[str(well.id)] == "test"]
        center, scale = normalization(training)
        model = registry.initialize_trajectory("B01", observations=len(FEATURES), actions=0, outputs=len(FEATURES)).eval()
        fit(model, training, center, scale)
        results = {well.id: score(well, model, center, scale) for well in test}
        by_acquisition = acquisition_scores(test, results, METHODS)
        summary[str(fold)] = {method: mean(scores[method][METRICS[0]] for scores in by_acquisition.values())
                              for method in METHODS}
        write_json(output / f"fold-{fold}.metrics.json", {"fold": fold, "well_scores": results,
                   "acquisition_scores": by_acquisition, "fold_nmae": summary[str(fold)],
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
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(options.output / "runtime-lock.json", {"python": platform.python_version(), "device": "cpu",
                   "torch_threads": torch.get_num_threads(), "packages": {"torch": str(torch.__version__),
                   "numpy": np.__version__, "h5py": h5py.__version__}}, freeze=True)
        run(options.manifest.resolve(), options.output)


if __name__ == "__main__":
    main()
