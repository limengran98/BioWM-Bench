"""Cross-check the S10 published acquisition index against the archived MAT and Table S2."""

import argparse
from collections import Counter
import csv
from datetime import date
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

from scipy.io import loadmat


REGISTRY_SHA256 = "16b964f85e261abf7edf7f9e737fc38bca5fd851804ea5296ccebdc7735363d8"
MACKTRACK_REGISTRY_CONFIG = (
    "https://api.github.com/repos/brookstaylorjr/MACKtrack/git/blobs/"
    "735bac466372aa4f044a8a399e5c9e8536e5b7ff"
)
REGISTRY_URL = (
    "https://docs.google.com/spreadsheets/d/e/"
    "2PACX-1vSmFCMOlGYOUzqYK1XMgyEWgAwx5bTqeNcgfr5BTIshxRnaeZPokbCggSAU5LXzSW9BF9zORoOmWASQ/"
    "pub?output=csv"
)


def audit(csv_path, mat_path, evidence_index):
    registry_bytes = csv_path.read_bytes()
    if sha256(registry_bytes).hexdigest() != REGISTRY_SHA256:
        raise ValueError("Acquisition index differs from the audited public snapshot")
    registry = {}
    reader = csv.DictReader(StringIO(registry_bytes.decode("utf-8-sig"), newline=""))
    for row in reader:
        number = row["#"].strip()
        if number.isdecimal():
            recording = int(number)
            if recording in registry:
                raise ValueError(f"Duplicate acquisition index recording {recording}")
            registry[recording] = row

    date_audit = json.loads((evidence_index / "s10-acquisition-date-audit.json").read_text())
    paper_audit = json.loads((evidence_index / "s10-publisher-experiment-audit.json").read_text())
    followup = json.loads((evidence_index / "s10-followup-archive-audit.json").read_text())
    mat_digest = sha256(mat_path.read_bytes()).hexdigest()
    if mat_digest != date_audit["archive_sha256"] or mat_digest != paper_audit["numeric_mat_sha256"]:
        raise ValueError("MAT file differs from the previously verified S10 archive")
    mat = loadmat(mat_path, simplify_cells=True, variable_names=["nfkb"])["nfkb"]
    mat_rows = {int(r["id"]): len(r["metrics"]["time_series"]) for r in mat}
    main_shared = {int(k): row["table"] for k, row in paper_audit["shared_recordings"].items()}
    paper_only_ids = set(paper_audit["main_recordings_missing_in_mat"])
    main_ids = main_shared.keys() | paper_only_ids
    if len(mat_rows) != len(mat) or len(main_ids) != paper_audit["main_recording_count"]:
        raise ValueError("Unexpected number of recording IDs")

    matches = {}
    for recording in sorted(mat_rows.keys() | main_ids):
        row = registry[recording]
        day = date.fromisoformat(row["Folder Name"].split("_", 1)[0]).isoformat()
        selector = row["t"].strip()
        if not re.fullmatch(r"1:\d+", selector):
            raise ValueError(f"Unexpected frame selector for recording {recording}")
        matches[recording] = {
            "date": day,
            "configured_frame_count": int(selector.split(":")[1]),
            "mat_trajectory_rows": mat_rows.get(recording),
            "in_main_paper_table": recording in main_ids,
        }
        if recording in main_shared:
            matches[recording]["paper_reported_frame_count"] = main_shared[recording]["frames"]

    known_dates = {int(k): day for k, day in date_audit["recording_id_to_published_acquisition_date"].items()}
    if any(matches[recording]["date"] != day for recording, day in known_dates.items()):
        raise ValueError("Acquisition date differs from the published loader comment")
    mat_dates = Counter()
    for recording, rows in mat_rows.items():
        mat_dates[matches[recording]["date"]] += rows
    paper_dates = {matches[recording]["date"] for recording in main_ids}
    followup_dates = set(followup["acquisition_date_audit"]["date_groups"])
    return {
        "source": "S10",
        "registry": REGISTRY_URL,
        "macktrack_registry_config": MACKTRACK_REGISTRY_CONFIG,
        "registry_sha256": REGISTRY_SHA256,
        "mat_sha256": mat_digest,
        "published_table_s2": paper_audit["table_s2"],
        "registry_numeric_recordings": len(registry),
        "mat_recordings": len(mat_rows),
        "mat_rows_by_acquisition_date": dict(sorted(mat_dates.items())),
        "prior_dated_recordings_confirmed": len(known_dates),
        "newly_dated_mat_recordings": sorted(mat_rows.keys() - known_dates.keys()),
        "paper_main_recordings": len(main_ids),
        "paper_main_acquisition_date_count": len(paper_dates),
        "registry_only_main_recordings_relative_to_mat": sorted(paper_only_ids),
        "shared_dates_with_dryad_followup": sorted(mat_dates.keys() & followup_dates),
        "recordings": matches,
        "scope": (
            "Dates come from recorded folder names. The frame selector records requested tracker indices. "
            "The archive still requires individual camera frame times, prefilter trajectories and independent "
            "biological preparation identifiers for the frozen benchmark split."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry_csv", type=Path)
    parser.add_argument("archive_mat", type=Path)
    parser.add_argument("evidence_index", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.registry_csv, args.archive_mat, args.evidence_index), indent=2))


if __name__ == "__main__":
    main()
