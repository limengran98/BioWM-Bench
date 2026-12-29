"""Run A1 on the 48 paired experimental conditions in the S01 archive."""

import argparse
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import platform
import posixpath
import re
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch

from .bergen_benchmark import RIDGE, write_json
from .interfaces import (DataCard, Observation, ObservedTarget, SourceCounts, SourceFile,
                         SplitMember, TaskCard, build_prediction_request, validate_splits)
from .prefix_forecast import FRAME_MINUTES, HISTORY, HORIZON, METHODS, METRICS, fit, normalization, score
from .registry import Registry
from .s02_benchmark import digest


SOURCE = "S01"
ORIGIN = "doi:10.17632/gkxzb5hcmk.1"
VERSION = "Mendeley-gkxzb5hcmk-v1"
CONVERSION = "s01-a1-prefix-v1"
VARIANT = "polarization_trajectory"
FEATURES = ("nuclear_NFkB",)
SIGNAL_SHEET = "time_series_no_bsl_ded"
FRAME_COUNT = 98
FOLDS = (1, 2)
STIMULI = ("CpG", "FLA", "FSL", "LPS", "P3K", "PIC", "R84", "TNF")
POLARIZERS = ("", "i0", "i3", "i4", "ib", "ig")
SUPPLEMENTAL = {
    "UST1.xlsx": "unstimulated_control",
    "UST2.xlsx": "unstimulated_control",
    "P3K_DHA.xlsx": "DHA_validation",
    "P3K_DHA_features.xlsx": "derived_DHA_features",
    "all_QCmetrics_files.zip": "published_QC",
}


@dataclass(frozen=True)
class Recording:
    id: str
    condition: str
    replicate: int
    values: np.ndarray

    @property
    def starts(self):
        return range(0, FRAME_COUNT - HISTORY - HORIZON + 1, HORIZON)

    def eligible(self, start):
        return np.isfinite(self.values[:, start:start + HISTORY, 0]).any(axis=1)

    def spec(self):
        return {"id": self.id, "condition": self.condition, "replicate": self.replicate,
                "cells": len(self.values), "frames": self.values.shape[1],
                "prediction_windows": sum(int(self.eligible(start).sum()) for start in self.starts)}


def column_number(cell):
    letters = re.match(r"[A-Z]+", cell).group()
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - ord("A") + 1
    return number - 1


def numeric_sheet(book, member, shared, label):
    rows = []
    with book.open(member) as stream:
        for _, row in ET.iterparse(stream, events=("end",)):
            if not row.tag.endswith("}row"):
                continue
            if row.attrib["r"] == "1":
                columns = [shared[int(cell.findtext("{*}v"))] for cell in row]
                if columns != [f"{label}_{i}" for i in range(1, FRAME_COUNT + 1)]:
                    raise ValueError(f"published {label} columns do not match the frame grid")
            else:
                if int(row.attrib["r"]) != len(rows) + 2:
                    raise ValueError("unexpected workbook row identity")
                values = np.full(FRAME_COUNT, np.nan, dtype=np.float64)
                for cell in row:
                    value = cell.findtext("{*}v")
                    if value is not None and cell.get("t", "n") == "n":
                        index = column_number(cell.attrib["r"])
                        values[index] = float(value)
                rows.append(values)
            row.clear()
    return np.stack(rows)


def read_recording(path):
    with ZipFile(path) as book:
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        relations = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        targets = {element.attrib["Id"]: element.attrib["Target"] for element in relations}
        members = {}
        for sheet in workbook.iterfind(".//{*}sheet"):
            relation = next(value for key, value in sheet.attrib.items() if key.endswith("}id"))
            target = targets[relation]
            members[sheet.attrib["name"]] = (target.lstrip("/") if target.startswith("/") else
                                               posixpath.normpath(posixpath.join("xl", target)))
        shared = ["".join(t.text or "" for t in element.iterfind(".//{*}t"))
                  for element in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        clock = numeric_sheet(book, members["time_h"], shared, "time_point")
        if clock.shape != (1, FRAME_COUNT) or not np.allclose(clock[0] * 60, np.arange(FRAME_COUNT) * FRAME_MINUTES):
            raise ValueError(f"{path.name} does not have the published five-minute clock")
        values = numeric_sheet(book, members[SIGNAL_SHEET], shared, "time_series").astype(np.float32)
    values[~np.isfinite(values)] = np.nan
    return Recording(path.stem, path.stem[:-1], int(path.stem[-1]), values[..., None])


@lru_cache(maxsize=1)
def load_source(manifest):
    receipt = json.loads(manifest.read_text())
    if receipt["source_id"] != SOURCE or receipt["acquisition_status"] != "acquired":
        raise ValueError("S01 requires the archived Mendeley v1.0 release")
    expected = {f"{stimulus}{polarizer}{rep}.xlsx"
                for stimulus in STIMULI for polarizer in POLARIZERS for rep in FOLDS}
    entries = {item["file"]: item for item in receipt["files"]}
    if set(entries) != expected | SUPPLEMENTAL.keys() or len(receipt["files"]) != len(entries):
        raise ValueError("S01 manifest must contain all 101 planned files")
    raw = manifest.parent.parent / "raw" / SOURCE
    files = []
    for name, entry in sorted(entries.items()):
        path = raw / name
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"{name} differs from the S01 acquisition receipt")
        files.append(SourceFile(entry["upstream_url"], path, entry["sha256"],
                                SUPPLEMENTAL.get(name, "paired_condition_trajectory")))
    records = [read_recording(raw / name) for name in sorted(expected)]
    return tuple(files), records


def membership(records, fold):
    if fold not in FOLDS:
        raise ValueError("unknown S01 replicate fold")
    members = [SplitMember(record.id, "test" if record.replicate == fold else "train",
                           {"condition_replicate": record.id, "released_replicate": str(record.replicate)})
               for record in records]
    validate_splits(members, ("condition_replicate", "released_replicate"))
    return {member.id: member.partition for member in members}


class S01Adapter:
    def _read(self, manifest):
        fold = json.loads(manifest.read_text())
        spec = json.loads((manifest.parent / "run-spec.json").read_text())
        files, records = load_source(Path(fold["acquisition_manifest"]))
        if (spec["source"], spec["version"], spec["conversion"], spec["file_sha256"]) != (
                SOURCE, VERSION, CONVERSION, {file.local_path.name: file.sha256 for file in files}):
            raise ValueError("source or protocol differs from the frozen S01 run")
        assignment = membership(records, fold["fold"])
        if assignment != spec["splits"][str(fold["fold"])]:
            raise ValueError("the S01 condition replicate splits differ from the frozen run")
        return files, records, assignment

    def data_card(self, manifest):
        files, records, _ = self._read(manifest)
        counts = SourceCounts(conditions=len(STIMULI) * len(POLARIZERS), samples=len(records),
                              cells=sum(len(record.values) for record in records),
                              prediction_windows=sum(record.spec()["prediction_windows"] for record in records),
                              task_instances=1)
        return DataCard(SOURCE, ORIGIN, VERSION, CONVERSION, "CC BY 4.0", files, counts,
                        "Mus musculus", {"nuclear_NFkB": "published image-background-normalized fluorescence"}, "min",
                        ("condition_replicate", "released_replicate"), "One tracked cell per published workbook row.",
                        "The trajectory prefix contains all model inputs.", "Workbook time_h records five-minute frames.",
                        "The 48 paired experimental conditions retain their released stimulus and polarization labels.",
                        "Prediction windows require a recorded prefix. Missing target measurements are masked.",
                        ("A1",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A1", VARIANT):
            raise KeyError((task, variant))
        self._read(manifest)
        return TaskCard(task, variant, CONVERSION, "trajectory", "published_condition_replicate", METRICS[0],
                        {"normalization": "training_channel_population_std", "aggregation": "window/cell/condition"},
                        FEATURES, (), (), FEATURES, "min", (HORIZON * FRAME_MINUTES,),
                        ((HISTORY - 1) * FRAME_MINUTES,), {})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        if partition not in {"train", "test"}:
            raise ValueError(f"unknown S01 partition {partition}")
        _, records, assignment = self._read(manifest)
        for record in records:
            if assignment[record.id] != partition:
                continue
            for start in record.starts:
                middle = start + HISTORY
                times = tuple(float(frame * FRAME_MINUTES) for frame in range(start, middle + HORIZON))
                history, target_times = times[:HISTORY], times[HISTORY:]
                for cell in np.flatnonzero(record.eligible(start)):
                    cell_id = f"{record.id}/{cell + 2}"
                    key = f"{cell_id}/{int(history[-1])}"
                    values = [float(value) if np.isfinite(value) else None
                              for value in record.values[cell, start:middle + HORIZON, 0]]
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
    return S01Adapter()


def run(manifest, output):
    files, records = load_source(manifest)
    registry = Registry.load()
    write_json(output / "run-spec.json", {"source": SOURCE, "task": "A1", "track": "controlled", "variant": VARIANT,
               "version": VERSION, "conversion": CONVERSION, "file_sha256": {f.local_path.name: f.sha256 for f in files},
               "features": FEATURES, "signal_sheet": SIGNAL_SHEET, "frame_minutes": FRAME_MINUTES, "history_frames": HISTORY,
               "horizon_frames": HORIZON, "stride_frames": HORIZON,
               "method_settings": registry.method_runtimes["methods"]["B01"]["settings"],
               "ridge": RIDGE, "methods": METHODS, "metrics": METRICS, "observation_rule": "finite published prefix",
               "visible_action_channels": [], "visible_context_keys": [],
               "scoring": "train-only scale; macro over windows, cells and condition replicate workbooks",
               "records": [record.spec() for record in records], "supplemental_files": SUPPLEMENTAL,
               "splits": {str(fold): membership(records, fold) for fold in FOLDS}}, freeze=True)
    summary = {}
    for fold in FOLDS:
        assignment = membership(records, fold)
        write_json(output / f"fold-{fold}.json", {"fold": fold, "acquisition_manifest": str(manifest)}, freeze=True)
        train = [record for record in records if assignment[record.id] == "train"]
        test = [record for record in records if assignment[record.id] == "test"]
        center, scale = normalization(train)
        model = registry.initialize_trajectory("B01", observations=1, actions=0, outputs=1).eval()
        fit(model, train, center, scale)
        scores = {record.id: score(record, model, center, scale) for record in test}
        summary[str(fold)] = {method: mean(result["methods"][method][METRICS[0]] for result in scores.values())
                              for method in METHODS}
        write_json(output / f"fold-{fold}.metrics.json", {"fold": fold, "condition_replicate_scores": scores,
                   "fold_nmae": summary[str(fold)], "train_center": center.tolist(), "train_scale": scale.tolist()})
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
