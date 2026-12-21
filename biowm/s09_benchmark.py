"""Prepare replicate-held-out S09 forecasts from the verified prefilter MAT inputs."""

from dataclasses import dataclass, field, replace
from functools import lru_cache
import json

import h5py
import numpy as np

from .grouped_prefix import Acquisition, GroupedPrefix, main
from .interfaces import SourceFile
from .prefix_forecast import HISTORY, HORIZON
from .s02_benchmark import digest


FRAMES = 190
MINIMUM_PREFIX_FRAMES = 151
FORECAST_STARTS = range(MINIMUM_PREFIX_FRAMES - HISTORY, FRAMES - HISTORY - HORIZON + 1, HORIZON)
FORECAST_ORIGINS = tuple(start + HISTORY - 1 for start in FORECAST_STARTS)
REPLICATES = (1, 2, 3)
ARCHIVE_MD5 = "6a326ae201dd50b9fda8454b613d1156"
ARCHIVE_URL = "https://ndownloader.figshare.com/files/51219452"
PREFIX_RULE = "First 151 frames and the forecast-origin value must be observed. Future missingness masks only the score."


@dataclass(frozen=True)
class PrefixReplicate(Acquisition):
    prefix_observed: np.ndarray = field(repr=False)

    @property
    def starts(self):
        return FORECAST_STARTS

    def eligible(self, start):
        if start not in self.starts:
            raise ValueError("The prediction origin is outside the S09 registered time grid")
        return self.prefix_observed & np.isfinite(self.values[:, start + HISTORY - 1, 0])


def coverage_counts(observed, prefix):
    """Count windows from visibility at the origin, then test future scoreability."""
    counts = []
    for origin in FORECAST_ORIGINS:
        eligible = prefix & observed[origin]
        truth = observed[origin + 1:origin + 1 + HORIZON, eligible]
        counts.append((int(eligible.sum()), int(truth.any(axis=0).sum()), int(truth.sum())))
    return np.asarray(counts, dtype=np.int64)


def coverage_rows(counts):
    return [{"origin_frame": origin + 1, "eligible_windows": int(eligible), "scored_windows": int(scored),
             "observed_targets": int(targets)}
            for origin, (eligible, scored, targets) in zip(FORECAST_ORIGINS, counts, strict=True)]


def replicate_evidence(store, replicate):
    data = store / "source-audit"
    proof = data / "S09-upstream/Data_files-members/cancerdata" / f"d{replicate}.receipt.json"
    audit = store / "payload/data/manifests" / f"S09.cancer-prefilter.d{replicate}.audit.json"
    if not proof.is_file() or not audit.is_file():
        raise FileNotFoundError(f"S09 replicate {replicate} requires a verified member and a well audit")
    receipt, reviewed = (json.loads(p.read_text(encoding="utf-8")) for p in (proof, audit))
    member = f"cancerdata/d{replicate}.mat"
    path = data / "S09-recovered-members/Data_files" / member
    if (receipt["source_id"], receipt["archive"], receipt["member"], receipt["published_archive_md5"],
            receipt["upstream_url"], reviewed["source_id"], reviewed["replicate"], reviewed["frames"],
            reviewed["member_sha256"]) != (
            "S09", "Data_files.zip", member, ARCHIVE_MD5, ARCHIVE_URL, "S09", replicate, FRAMES, receipt["sha256"]):
        raise ValueError(f"S09 replicate {replicate} evidence is inconsistent")
    if path.stat().st_size != receipt["bytes"] or digest(path) != receipt["sha256"]:
        raise ValueError(f"S09 replicate {replicate} differs from its verified member")
    return SourceFile(ARCHIVE_URL, path, receipt["sha256"], "prefilter_matlab_member"), reviewed


def read_replicate(source_file, reviewed):
    replicate = reviewed["replicate"]
    values, cells = [], []
    with h5py.File(source_file.local_path, "r") as archive:
        wells = archive[f"d{replicate}"]
        if wells.shape not in ((1, 96), (96, 1)) or wells.attrs.get("MATLAB_class") != b"cell":
            raise ValueError(f"Unexpected S09 MATLAB well array in replicate {replicate}")
        refs = wells[()].ravel()
        memberships = {row["well"]: row["tracks"] for row in reviewed["wells"]}
        empty = set(reviewed["empty_wells"])
        if (not memberships or len(memberships) != len(reviewed["wells"]) or memberships.keys() & empty
                or memberships.keys() | empty != set(range(1, 97))):
            raise ValueError("S09 well audit does not account for all 96 slots")
        for slot, tracks in sorted(memberships.items()):
            dataset = archive[refs[slot - 1]]["data"]["ekar"]
            if dataset.ndim != 2 or dataset.shape[0] < FRAMES or dataset.shape[1] != tracks:
                raise ValueError(f"S09 audited dimensions differ within replicate {replicate}, well {slot}")
            table = dataset[:FRAMES].T.astype(np.float32)
            table[~np.isfinite(table)] = np.nan
            values.append(table)
            cells.extend(f"well-{slot:02d}/source-row-{row:05d}" for row in range(1, len(table) + 1))
    data = np.concatenate(values)
    observed = np.isfinite(data)
    prefix = observed[:, :MINIMUM_PREFIX_FRAMES].all(axis=1)
    counts = reviewed["counts"]
    if (len(cells), int(prefix.sum()), int(observed.all(axis=1).sum()), int((prefix & ~observed[:, -1]).sum())) != (
            counts["tracks"], counts["contiguous_151_frame_prefix"], counts["complete_190_frames"],
            counts["eligible_prefix_missing_final_frame"]):
        raise ValueError(f"S09 replicate {replicate} differs from the prefilter audit")
    expected_coverage = reviewed.get("forecast_coverage")
    if expected_coverage is not None and coverage_rows(coverage_counts(observed.T, prefix)) != expected_coverage:
        raise ValueError(f"S09 replicate {replicate} window coverage differs from the prefilter audit")
    return PrefixReplicate(f"replicate-{replicate}", tuple(cells), 0.0, data[..., None], prefix)


class S09(GroupedPrefix):
    source = "S09"
    origin = "doi:10.6084/m9.figshare.27047617"
    version = "Figshare-27047617-v1"
    conversion = "s09-cancer-prefilter-a1-v1"
    variant = "erk_same_cell_prefix"
    license = "CC BY 4.0"
    species = "Homo sapiens"
    features = ("EKAR",)
    units = ("published ERK FRET reporter ratio",)
    scope = "Three cancer-cohort replicate MAT members before the author's complete-track and endpoint export filters."
    observation_rule = PREFIX_RULE
    frame_minutes = 6
    folds = len(REPLICATES)
    parser_packages = {"h5py": h5py.__version__}

    @lru_cache(maxsize=1)
    def load(self, manifest):
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        if doc["source_id"] != self.source or not any(
                row["file"] == "Data_files.zip" and row["upstream_url"] == ARCHIVE_URL for row in doc["files"]):
            raise ValueError("Expected the S09 acquisition manifest for the pinned Figshare release")
        store = manifest.resolve().parents[3]
        evidence = [replicate_evidence(store, rep) for rep in REPLICATES]
        files, audits = zip(*evidence)
        groups = [read_replicate(file, audit) for file, audit in evidence]
        return files, groups, {"scope": self.scope, "samples": sum(row["present_wells"] for row in audits),
                               "well_groups": "replicate and MATLAB well slot", "observation_rule": PREFIX_RULE,
                               "forecast_coverage": {str(row["replicate"]): row["forecast_coverage"]
                                                     for row in audits if "forecast_coverage" in row},
                               "replicate_counts": {str(row["replicate"]): row["counts"] for row in audits}}

    def data_card(self, manifest):
        return replace(super().data_card(manifest), quality_and_missingness=PREFIX_RULE)


def adapter():
    return S09()


if __name__ == "__main__":
    main(adapter())
