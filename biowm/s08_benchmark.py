"""Replay measured nuclear fluorescence prefixes from all six S08 acquisitions."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
from gzip import GzipFile
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .grouped_prefix import Acquisition, GroupedPrefix, checked_files, main
from .interfaces import SplitMember, validate_splits
from .prefix_forecast import HISTORY, HORIZON


ARCHIVE = "Nalecz-Jawecki_et_al--Source_Data.zip"
ARCHIVE_ROOT = "Nalecz-Jawecki_et_al--Source_Data"
ACQUISITIONS = {
    "2024-07-30-STE1": ("ste1_0C", "ste1_03C", "ste1_1C", "ste1_3C"),
    "2024-08-08-STE1": ("ste1_C0", "ste1_C03", "ste1_C1", "ste1_C3"),
    "2024-10-22-BEAS2B": ("b2b_B2B", "b2b_criz", "b2b_trem", "b2b_CSA"),
    "2024-11-27-BEAS2B": ("wt", "criz", "trm", "csa"),
    "2024-12-23-BEAS2B": ("b2b_ctrl", "b2b_T_C", "b2b_tram", "b2b_CSA"),
    "2025-02-04-BEAS2B": ("b2b_ctrl", "b2b_tc", "b2b_t", "b2b_c"),
}
ELAPSED_SECONDS = 60
REPORTER = "nuc_ERKKTR_intensity_mean"


def member_names(acquisition, wells):
    directory = PurePosixPath(ARCHIVE_ROOT, acquisition, "01-tracking-16bit")
    return tuple(str(directory / f"{well}_{repeat}-tracks_small.csv.gz")
                 for well in wells for repeat in (1, 2))


def read_well(archive, member):
    columns = {"track_id": np.int64, "time_in_seconds": np.int64, REPORTER: np.float32}
    with archive.open(member) as stream, GzipFile(fileobj=stream) as decompressed:
        table = pd.read_csv(decompressed, usecols=list(columns), dtype=columns)
    seconds = table["time_in_seconds"].to_numpy()
    tracks = table["track_id"].to_numpy()
    if not len(seconds) or (seconds < 0).any() or (seconds % ELAPSED_SECONDS).any() or (tracks < 0).any():
        raise ValueError(f"{member} has invalid track IDs or a non-minute clock")
    if table.duplicated(["track_id", "time_in_seconds"]).any():
        raise ValueError(f"{member} has conflicting measurements for a track and frame")
    # Keep one-row and fragmented tracks in the coverage count. Missing frames stay masked.
    ids, rows = np.unique(tracks, return_inverse=True)
    frame = seconds // ELAPSED_SECONDS
    values = np.full((len(ids), int(frame.max()) + 1, 1), np.nan, dtype=np.float32)
    signal = table[REPORTER].to_numpy()
    valid = np.isfinite(signal)
    values[rows[valid], frame[valid], 0] = signal[valid]
    well = PurePosixPath(member).name.removesuffix("-tracks_small.csv.gz")
    cell_ids = tuple(f"{well}/{track}" for track in ids)
    return cell_ids, values, {"rows": len(table), "tracks": len(ids), "frames": values.shape[1],
                             "missing_measurements": int((~valid).sum())}


class S08(GroupedPrefix):
    source = "S08"
    origin = "doi:10.5281/zenodo.15282876"
    version = "Zenodo-15282876-v1"
    conversion = "s08-a1-nuclear-prefix-v1"
    variant = "published_nuclear_fluorescence_prefix"
    license = "Zenodo public release, license unspecified"
    species = "Homo sapiens"
    features = ("ERK_KTR_nuclear_fluorescence",)
    units = ("published 16-bit fluorescence intensity",)
    scope = ("Measured nuclear ERK-KTR fluorescence from all 48 tracked wells. "
             "Inputs contain the observed history of a single published track.")
    frame_minutes = ELAPSED_SECONDS / 60
    folds = 2
    parser_packages = {"pandas": pd.__version__}

    def data_card(self, manifest):
        card = super().data_card(manifest)
        return replace(card, counts=replace(card.counts, cells=None),
                       pairing="Rows sharing a published track ID within one well. Track fragments do not count as distinct biological cells.")

    def assignments(self, groups):
        names = {group.id for group in groups}
        if names != set(ACQUISITIONS) or len(names) != len(groups):
            raise ValueError("S08 requires all six published acquisition dates")
        lines = Counter(name[11:] for name in names)
        if lines != {"STE1": 2, "BEAS2B": 4}:
            raise ValueError("S08 acquisition line counts have changed")
        # Each fold holds out a whole STE1 date and two whole BEAS2B dates.
        by_line = {line: sorted(name for name in names if name[11:] == line) for line in lines}
        assignments = {}
        for fold in range(self.folds):
            test = {name for family in by_line.values() for name in family[fold::self.folds]}
            members = [SplitMember(name, "test" if name in test else "train", {"acquisition": name})
                       for name in sorted(names)]
            validate_splits(members, ("acquisition",))
            assignments[str(fold + 1)] = {member.id: member.partition for member in members}
        return assignments

    @lru_cache(maxsize=1)
    def load(self, manifest):
        files = tuple(checked_files(manifest, self.source, (ARCHIVE,)))
        members = {name: member_names(name, wells) for name, wells in ACQUISITIONS.items()}
        groups, wells = [], {}
        with ZipFile(files[0].local_path) as archive:
            expected = {member for acquisition in members.values() for member in acquisition}
            actual = [name for name in archive.namelist() if "/01-tracking-16bit/" in name
                      and name.endswith(".csv.gz")]
            if set(actual) != expected or len(actual) != len(expected):
                raise ValueError("S08 raw tracking file coverage differs from the published release")
            for acquisition, paths in sorted(members.items()):
                cell_ids, arrays = [], []
                for member in paths:
                    ids, values, wells[member] = read_well(archive, member)
                    cell_ids.extend(ids)
                    arrays.append(values)
                frames = max(array.shape[1] for array in arrays)
                aligned = np.full((len(cell_ids), frames, 1), np.nan, np.float32)
                offset = 0
                for array in arrays:
                    end = offset + len(array)
                    aligned[offset:end, :array.shape[1]] = array
                    offset = end
                group = Acquisition(acquisition, tuple(cell_ids), 0.0, aligned)
                if not any(np.isfinite(aligned[group.eligible(start), start + HISTORY:start + HISTORY + HORIZON]).any()
                           for start in group.starts):
                    raise ValueError(f"{acquisition} has no valid held-out forecast labels")
                groups.append(group)
                print(f"S08 {acquisition} verified {len(cell_ids):,} published tracks across {len(paths)} wells",
                      flush=True)
        coverage = {"samples": len(wells), "wells": wells,
                    "measurement": REPORTER,
                    "grouping": "acquisition date, well tracking file, published track ID"}
        return files, groups, coverage


def adapter():
    return S08()


if __name__ == "__main__":
    main(adapter())
