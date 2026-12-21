"""Adapter for the two published M03 single-cell trajectory workbooks."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from math import isfinite
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from .interfaces import (Action, ContextValue, DataCard, Observation, ObservedTarget,
                         SourceCounts, SourceFile, SplitMember, SplitWindow, TaskCard,
                         build_prediction_request, validate_splits, validate_windows)

SOURCE = "M03"
ORIGIN = "doi:10.7554/eLife.82017"
VERSION = "eLife-source-data-v2"
CONVERSION = "bergen-a1-v1"
VARIANT = "same_cell_signals"
FEATURES = ("Msn2_ratio", "Dot6_ratio")
WORKBOOKS = {"elife-82017-data1-v2.xlsx": "AGY1328", "elife-82017-data2-v2.xlsx": "AGY1813"}
FRAME_MINUTES = 6
SALT_MINUTE = 72
HISTORY_FRAMES = 8
HORIZON_FRAMES = 6
FIRST_ORIGIN = 11
SALT = (Action("nacl_step", SALT_MINUTE, None, 1.0, SALT_MINUTE, scheduled_at=0.0),)


@dataclass(frozen=True)
class Track:
    strain: str
    replicate: int
    colony: str
    cell: str
    values: tuple

    @property
    def experiment(self):
        return f"{self.strain}/r{self.replicate}"

    @property
    def colony_id(self):
        return f"{self.experiment}/colony-{self.colony}"

    @property
    def series(self):
        return f"{self.colony_id}/cell-{self.cell}"


def source_files(acquisition):
    doc = json.loads(acquisition.read_text(encoding="utf-8"))
    if doc.get("source_id") != SOURCE or doc.get("acquisition_status") != "acquired":
        raise ValueError("expected an acquired M03 manifest")
    files = []
    for row in doc["files"]:
        path = Path(row["path"])
        if row["file"] not in WORKBOOKS or path.name != row["file"]:
            raise ValueError(f"unexpected M03 workbook {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != row["bytes"] or digest != row["sha256"]:
            raise ValueError(f"M03 file integrity mismatch {path}")
        files.append(SourceFile(row["upstream_url"], path, digest, "trajectory_workbook"))
    if len(files) != len(WORKBOOKS) or {f.local_path.name for f in files} != WORKBOOKS.keys():
        raise ValueError("M03 manifests must contain both published workbooks")
    return tuple(sorted(files, key=lambda record: record.local_path.name))


def worksheet_rows(path):
    with ZipFile(path) as book:
        shared = ET.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in item.findall(".//{*}t")) for item in shared]
        one = ET.fromstring(book.read("xl/workbook.xml")).find(".//{*}sheet")
        if one is None or one.attrib.get("name") != WORKBOOKS[path.name]:
            raise ValueError(f"unexpected M03 worksheet {path.name}")
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    for row in sheet.findall(".//{*}row"):
        values = {}
        for cell in row.findall("{*}c"):
            column = re.match(r"[A-Z]+", cell.attrib["r"]).group()
            value = cell.findtext("{*}v")
            kind = cell.attrib.get("t")
            if kind == "s" and value is not None:
                value = strings[int(value)]
            elif kind == "inlineStr":
                value = "".join(c.text or "" for c in cell.findall(".//{*}t"))
            elif kind == "e":
                value = None
            values[column] = value
        yield values


def number(value):
    if value in (None, "", "NA", "NaN", "nan"):
        return None
    value = float(value)
    return value if isfinite(value) else None


def read_workbook(path):
    rows = iter(worksheet_rows(path))
    header = next((row for row in rows if row.get("A") == "cell_numb"), None)
    if header is None or (header.get("B"), header.get("C")) != ("colony_numb", "replicate"):
        raise ValueError(f"missing cell, colony or replicate keys in {path.name}")
    columns = {label: col for col, label in header.items() if label}
    strain = WORKBOOKS[path.name]
    unique = set()
    for row in rows:
        if not row.get("A"):
            continue
        cell, colony, replicate = row["A"], row.get("B"), int(row["C"])
        if not colony or replicate not in (1, 2, 3) or cell in unique:
            raise ValueError(f"invalid or duplicate cell {cell} in {path.name}")
        unique.add(cell)
        length = 37 if strain == "AGY1328" else 43 if replicate == 3 else 45
        values = tuple(tuple(number(row.get(columns[f"{feature}_T{step:02}"])) for feature in FEATURES)
                       for step in range(1, length + 1))
        yield Track(strain, replicate, colony, cell, values)


def origins(track):
    return range(FIRST_ORIGIN, len(track.values) - HORIZON_FRAMES, HORIZON_FRAMES)


def prepare_fold(acquisition, fold):
    """Freeze replicate and colony ownership before any fitting or scoring."""
    if fold not in (1, 2, 3):
        raise ValueError("M03 has three held-out replicate blocks")
    files = source_files(acquisition)
    tracks = tuple(track for file in files for track in read_workbook(file.local_path))
    groups = []
    windows = []
    for track in tracks:
        partition = "test" if track.replicate == fold else "train"
        groups.append(SplitMember(track.series, partition, {"replicate_block": str(track.replicate),
                         "experiment": track.experiment, "colony": track.colony_id}))
        windows.extend(SplitWindow(track.series, partition, (i - HISTORY_FRAMES + 1) * FRAME_MINUTES,
                                   (i + HORIZON_FRAMES) * FRAME_MINUTES) for i in origins(track))
    validate_splits(groups, ("replicate_block", "experiment", "colony"))
    validate_windows(windows)
    manifest = {
        "source": SOURCE, "source_version": VERSION, "conversion": CONVERSION, "fold": fold,
        "acquisition_manifest": str(acquisition), "files": {f.local_path.name: f.sha256 for f in files},
        "counts": dict(Counter(track.experiment for track in tracks)),
        "groups": [{"id": m.id, "partition": m.partition, "groups": dict(m.groups)} for m in groups],
        "windows": len(windows), "features": list(FEATURES), "minutes_per_frame": FRAME_MINUTES,
        "history_frames": HISTORY_FRAMES, "horizon_frames": HORIZON_FRAMES,
        "first_origin_frame": FIRST_ORIGIN + 1, "action_first_present_frame": SALT_MINUTE // FRAME_MINUTES + 1,
    }
    return manifest, files, tracks


class BergenAdapter:
    @staticmethod
    @lru_cache(maxsize=3)
    def read_frozen(manifest):
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        regenerated, files, tracks = prepare_fold(Path(saved["acquisition_manifest"]), saved["fold"])
        if regenerated != saved:
            raise ValueError("M03 raw data or split differs from the frozen manifest")
        return saved, files, tracks

    def data_card(self, manifest):
        saved, files, tracks = self.read_frozen(manifest)
        counts = SourceCounts(independent_experiments=len(saved["counts"]), action_programs=1,
                              cells=len(tracks), prediction_windows=saved["windows"])
        return DataCard(SOURCE, ORIGIN, VERSION, CONVERSION, "CC BY 4.0", files, counts,
                        "Saccharomyces cerevisiae", {name: "unitless nuclear localization ratio" for name in FEATURES},
                        "min", ("experiment", "replicate_block", "colony"), "same cell across frames",
                        "Fixed open-loop NaCl protocol. T12 is the last baseline frame and T13 is the first post-addition frame.",
                        "6 min between frames, 8-frame input and 6-frame target", "AGY1328 and AGY1813",
                        "Published frame counts by strain and replicate. Blank measurements are masked.", ("A1",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A1", VARIANT):
            raise KeyError((task, variant))
        self.read_frozen(manifest)
        return TaskCard(task, variant, CONVERSION, "trajectory", "replicate_block", "normalized_mae",
                        {"scale": "training_channel_population_std", "aggregation": "window/cell/colony/experiment"},
                        FEATURES, ("strain",), ("nacl_step",), FEATURES, "min", (36.0,), (42.0,), {})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        if partition not in ("train", "test"):
            raise ValueError(f"unknown M03 partition {partition}")
        saved, _, tracks = self.read_frozen(manifest)
        for track in tracks:
            if ("test" if track.replicate == saved["fold"] else "train") != partition:
                continue
            for origin in origins(track):
                first = origin - HISTORY_FRAMES + 1
                observations = tuple(Observation(feature, i * FRAME_MINUTES, i * FRAME_MINUTES,
                                                 track.values[i][column], track.series)
                                     for i in range(first, origin + 1) for column, feature in enumerate(FEATURES))
                target_times = tuple(float(j * FRAME_MINUTES) for j in range(origin + 1, origin + HORIZON_FRAMES + 1))
                identifier = f"{track.series}/T{origin + 1:02}"
                request = build_prediction_request(identifier, "trajectory", origin * FRAME_MINUTES, target_times,
                    observations, SALT, {"strain": ContextValue(track.strain, 0)}, observation_channels=card.observation_channels,
                    action_channels=card.action_channels, context_keys=card.context_keys, target_features=card.target_features,
                    history_start=first * FRAME_MINUTES)
                target = ObservedTarget(identifier, track.experiment, "trajectory", target_times, FEATURES,
                                        track.values[origin + 1:origin + HORIZON_FRAMES + 1])
                yield request, target


def adapter():
    return BergenAdapter()
