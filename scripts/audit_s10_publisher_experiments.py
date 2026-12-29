"""Compare S10's published experiment inventory with its numerical releases."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat


TABLE = "https://www.ebi.ac.uk/biostudies/files/S-EPMC8184127/NIHMS1708596-supplement-4.xlsx"
TABLE_SHA256 = "82ff3c30a45e35c7e3dbbfe866c833989f6ea63fda84c4e3199601a00596446c"
ARCHIVE_SHA256 = "403ff5cd78102d0d8b2b837f47c26930d6a48b3e4c71188a63b08fbe694a874d"
FOLLOWUP_SHA256 = "69bf49aafa8b77c6785cfd3d2350cbc3cf4ec895536d910fd66c76540287c75d"
HEADERS = ("ID", "Experiment Name", "cell count", "# of frames", "# of datapoints")


def verify(path, expected):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name} differs from the verified release")


def published_experiments(path):
    verify(path, TABLE_SHA256)
    with closing(load_workbook(path, data_only=True, read_only=True)) as book:
        rows = list(book["Sheet1"].values)
    if rows[0] != HEADERS:
        raise ValueError("Unexpected Table S2 schema")

    records = {}
    main = {}
    subtotal = None
    for line, (record, _, cells, frames, points) in enumerate(rows[1:], 2):
        if isinstance(record, str) and record.strip() == "Subtotal" and subtotal is None:
            subtotal = (cells, points)
        if type(record) is not int:
            continue
        if record in records or any(type(value) is not int or value < 1 for value in (cells, frames, points)):
            raise ValueError(f"Invalid experiment in Table S2 row {line}")
        records[record] = {"table_row": line, "cells": cells, "frames": frames, "data_points": points}
        if subtotal is None:
            main[record] = records[record]
    if not main or subtotal != tuple(sum(row[key] for row in main.values()) for key in ("cells", "data_points")):
        raise ValueError("Table S2 main experiment rows do not reproduce the published subtotal")
    return records, main


def numerical_experiments(archive, main):
    verify(archive, ARCHIVE_SHA256)
    entries = loadmat(archive, variable_names=["nfkb"], simplify_cells=True)["nfkb"]
    records = {}
    for entry in entries:
        record = entry["id"]
        values = entry["metrics"]["time_series"]
        if type(record) is not int or record in records or values.ndim != 2:
            raise ValueError("Unexpected or repeated MATLAB recording ID")
        finite = np.isfinite(values)
        result = {"rows": values.shape[0], "columns": values.shape[1], "finite_values": int(finite.sum()),
                  "complete_rows": int(finite.all(axis=1).sum())}
        if record in main and values.shape[1] > main[record]["frames"]:
            after = finite[:, main[record]["frames"]:]
            result["rows_with_finite_values_after_table_frame_count"] = int(after.any(axis=1).sum())
            result["finite_values_after_table_frame_count"] = int(after.sum())
        records[record] = result
    return records


def audit(table, archive, followup):
    published, main = published_experiments(table)
    numerical = numerical_experiments(archive, main)
    shared = sorted(main.keys() & numerical.keys())
    followup = json.loads(followup.read_text())
    dates = followup["acquisition_date_audit"]["recording_id_to_date"]
    counts = followup["recording_counts"]
    if ((followup["source_id"], followup["sha256"]) != ("S10", FOLLOWUP_SHA256)
            or dates.keys() != counts.keys()):
        raise ValueError("Unexpected S10 follow-up date inventory")
    shared_followup = sorted(published.keys() & {int(key) for key in counts})
    return {
        "source": "S10",
        "paper": "https://doi.org/10.1016/j.immuni.2021.04.011",
        "table_s2": TABLE,
        "table_sha256": TABLE_SHA256,
        "numeric_mat_sha256": ARCHIVE_SHA256,
        "published_recording_count": len(published),
        "main_recording_count": len(main),
        "main_published_cells": sum(row["cells"] for row in main.values()),
        "main_published_data_points": sum(row["data_points"] for row in main.values()),
        "main_frames_by_recording_count": dict(Counter(row["frames"] for row in main.values())),
        "mat_recording_count": len(numerical),
        "mat_rows": sum(row["rows"] for row in numerical.values()),
        "mat_fully_finite_rows": sum(row["complete_rows"] for row in numerical.values()),
        "shared_recordings": {key: {"table": main[key], "mat": numerical[key]} for key in shared},
        "shared_recordings_with_equal_cell_counts": [key for key in shared if main[key]["cells"] == numerical[key]["rows"]],
        "main_recordings_missing_in_mat": sorted(main.keys() - numerical.keys()),
        "mat_recordings_missing_in_main_table": sorted(numerical.keys() - main.keys()),
        "followup_archive_sha256": followup["sha256"],
        "followup_shared_recordings": {
            key: {"table": published[key], "followup_rows": counts[str(key)], "followup_date": dates[str(key)]}
            for key in shared_followup
        },
        "scope": "Recording IDs support inventory joins. Differences in row counts and frame axes require cell-level provenance and a valid observation clock before freezing forecasts.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="Published Table S2 workbook")
    parser.add_argument("archive", type=Path, help="Pinned numerical nfkb.mat release")
    parser.add_argument("followup", type=Path, help="Verified follow-up archive inventory with acquisition dates")
    args = parser.parse_args()
    print(json.dumps(audit(args.table, args.archive, args.followup), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
