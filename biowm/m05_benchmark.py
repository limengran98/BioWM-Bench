"""Score same-cell forecasts from the published M05 Figure 1E input matrices."""

from dataclasses import dataclass
from functools import lru_cache
import json
from zipfile import ZipFile

import numpy as np

from .grouped_prefix import Acquisition, GroupedPrefix, main
from .interfaces import SourceFile
from .prefix_forecast import HISTORY, HORIZON
from .s02_benchmark import digest


ARCHIVE = "Figure1_Data.zip"
ANALYSIS_BLOB = "e7e09157842f1aa1808567563e57172a0b7b3ed5"
# Figure 1 notebook cells 46, 52 and 55 identify the inputs, clock and author groups.
# Positions and filename dates within the April group are technical subdivisions.
ACQUISITIONS = {
    "author-april-group": (
        "20180416_p1CTSeed_2m", "20180416_p1CTSeed_3m", "20180416_p1CTSeed_5m",
        "20180416_p1CTSeed_7m", "20180416_p1CTSeed_9m", "20180416_p2CTSeed_2m",
        "20180416_p2CTSeed_3m", "20180416_p2CTSeed_5m", "20180416_p2CTSeed_7m",
        "20180417_p2CTSeed_9m",
    ),
    "author-20180529-group": ("20180601_p1CTSeed_1m2m", "20180601_p2CTSeed_1m2m"),
}


@dataclass(frozen=True)
class FigureAcquisition(Acquisition):
    recorded_frames: np.ndarray

    def eligible(self, start):
        full_recording_window = self.recorded_frames >= start + HISTORY + HORIZON
        return full_recording_window & super().eligible(start)


def checked_archive(manifest):
    receipt = json.loads(manifest.read_text())
    entries = receipt["files"]
    if (receipt["source_id"], receipt["acquisition_status"], receipt["verified_files"],
            receipt["planned_files"], len(entries)) != ("M05", "acquired", 14, 14, 14):
        raise ValueError("M05 requires the verified fourteen-archive release")
    matches = [entry for entry in entries if entry["file"] == ARCHIVE]
    if len(matches) != 1:
        raise ValueError(f"M05 needs one receipt for {ARCHIVE}")
    entry = matches[0]
    path = manifest.parent.parent / "raw" / "M05" / ARCHIVE
    if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
        raise ValueError(f"{ARCHIVE} differs from the M05 acquisition receipt")
    return SourceFile(entry["upstream_url"], path, entry["sha256"], "published_source_archive")


def read_field(archive, name):
    members = {channel: f"Figure1_Data/{name}_{channel}.csv" for channel in ("nuc", "cyt", "bkg")}
    with archive.open(members["nuc"]) as stream:
        nucleus = np.loadtxt(stream, delimiter=",", ndmin=2)
    with archive.open(members["cyt"]) as stream:
        cytoplasm = np.loadtxt(stream, delimiter=",", ndmin=2)
    with archive.open(members["bkg"]) as stream:
        background = np.loadtxt(stream, delimiter=",", ndmin=2)
    frames, slots = nucleus.shape
    if cytoplasm.shape != nucleus.shape or background.shape != (1, frames) or frames < HISTORY + HORIZON:
        raise ValueError(f"Unexpected M05 signal or clock shape for {name}")
    numerator = nucleus - background.T
    denominator = cytoplasm - background.T
    observed = np.isfinite(numerator) & np.isfinite(denominator) & (numerator > 0) & (denominator > 0)
    enrichment = np.full_like(numerator, np.nan)
    np.divide(numerator, denominator, where=observed, out=enrichment)
    positions = np.flatnonzero(observed.any(axis=0))
    values = enrichment[:, positions].T.astype(np.float32)[..., None]
    if not len(positions) or not np.array_equal(np.isfinite(values[..., 0]), observed[:, positions].T):
        raise ValueError(f"Unexpected missing or nonfinite M05 values for {name}")
    counts = {"archive_members": members, "frames": frames, "column_slots": slots,
              "observed_track_columns": len(positions), "observed_cell_frames": int(observed.sum())}
    return tuple(f"{name}/column-{column + 1}" for column in positions), values, counts


class M05(GroupedPrefix):
    source = "M05"
    origin = "doi:10.17632/jxjnjmmj83.1"
    version = "Mendeley-jxjnjmmj83-v1"
    conversion = "m05-figure1e-a1-v1"
    variant = "figure1e_same_cell_enrichment"
    license = "Mendeley public release"
    species = "Saccharomyces cerevisiae"
    features = ("Crz1_nuclear_cytoplasmic_enrichment",)
    units = ("background-subtracted fluorescence ratio",)
    scope = "Figure 1E periodic observations with an explicit clock and author acquisition grouping."
    frame_minutes = 0.5
    folds = 2
    parser_packages = {}

    @lru_cache(maxsize=1)
    def load(self, manifest):
        file = checked_archive(manifest)
        groups, field_index = [], {}
        with ZipFile(file.local_path) as archive:
            for group, fields in ACQUISITIONS.items():
                keys, values, lengths = [], [], []
                records = [read_field(archive, field) for field in fields]
                max_frames = max(data.shape[1] for _, data, _ in records)
                for name, (cells, data, counts) in zip(fields, records):
                    frames = data.shape[1]
                    keys.extend(cells)
                    values.append(np.pad(data, ((0, 0), (0, max_frames - frames), (0, 0)), constant_values=np.nan))
                    lengths.extend([frames] * len(cells))
                    field_index[name] = {"acquisition": group, **counts}
                groups.append(FigureAcquisition(group, tuple(keys), 0.0, np.concatenate(values), np.asarray(lengths)))
        audit = {"fields": field_index, "samples": len(field_index), "acquisition_groups": ACQUISITIONS,
                 "author_notebook_git_blob": ANALYSIS_BLOB, "author_notebook_cells": [20, 46, 52, 55],
                 "measurement": "per-frame background subtraction followed by nuclear/cytoplasmic ratio",
                 "track_rule": "retain every column with a measurement; mask invalid frames individually",
                 "clock_rule": "use original ordered rows, 0.5-minute interval, no interpolation or tail padding as labels",
                 "scope": self.scope}
        return (file,), groups, audit


def adapter():
    return M05()


if __name__ == "__main__":
    main(adapter())
