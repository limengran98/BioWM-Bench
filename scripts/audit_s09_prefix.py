"""Audit measured MCF10A ERK forecast windows in two verified S09 workbooks."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import zip_longest
import json
from math import isfinite
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile


FRAMES = 190
FRAME_MINUTES = 6
HISTORY = 8
HORIZON = 4
MINIMUM_PREFIX_FRAMES = 151
TRACE = "df_erk_MCF10A.xlsx"
INDEX = "df_tx_MCF10A.xlsx"


def workbook_rows(path, width):
    with ZipFile(path) as book:
        sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        if len(sheets) != 1 or sheets[0].get("name") != "Sheet1":
            raise ValueError(f"Unexpected worksheets in {path.name}")
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            shared = ["".join(item.itertext()) for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        columns = {}
        expected_row = 1
        with book.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ET.iterparse(stream, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                if int(row.attrib["r"]) != expected_row:
                    raise ValueError(f"Unexpected row identity in {path.name}")
                expected_row += 1
                values = [None] * width
                for cell in row:
                    ref = cell.attrib["r"]
                    letters = ref.rstrip("0123456789")
                    if letters not in columns:
                        index = 0
                        for letter in letters:
                            index = 26 * index + ord(letter) - ord("A") + 1
                        columns[letters] = index - 1
                    index = columns[letters]
                    if not 0 <= index < width:
                        raise ValueError(f"Unexpected column {ref} in {path.name}")
                    value = cell.findtext("{*}v")
                    kind = cell.get("t", "n")
                    if kind == "s" and value is not None:
                        values[index] = shared[int(value)]
                    elif kind == "inlineStr":
                        values[index] = "".join(node.text or "" for node in cell.iterfind(".//{*}t"))
                    elif kind == "n" and value is not None:
                        number = float(value)
                        values[index] = number if isfinite(number) else None
                row.clear()
                yield values


def cell_records(traces, metadata):
    if next(traces) != [f"df_erk{i}" for i in range(1, FRAMES + 1)]:
        raise ValueError("The trace workbook differs from the published ERK frame grid")
    if next(metadata) != ["Treatment", "Well of Origin", "Replicate"]:
        raise ValueError("The grouping workbook differs from the published field list")
    for trace, labels in zip_longest(traces, metadata):
        if trace is None or labels is None:
            raise ValueError("The two same-cell workbooks have different row counts")
        treatment, well, replicate = labels
        if not treatment or replicate not in (1, 2, 3):
            raise ValueError("Missing treatment or unknown replicate")
        if not (isinstance(well, float) and well.is_integer() and 0 < well <= 96):
            if not (isinstance(well, str) and re.fullmatch(r"[1-9][0-9]?", well) and int(well) <= 96):
                raise ValueError("Unexpected well-of-origin field")
        yield trace, int(replicate), int(well)


def hash_file(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def audit(directory):
    trace, index = directory / TRACE, directory / INDEX
    origins = range(MINIMUM_PREFIX_FRAMES - 1, FRAMES - HORIZON, HORIZON)
    rows, wells = Counter(), Counter()
    complete_tracks, last_frame_present = Counter(), Counter()
    prefix, cells, windows, points, by_origin = (Counter() for _ in range(5))
    for values, replicate, well in cell_records(workbook_rows(trace, FRAMES), workbook_rows(index, 3)):
        rows[replicate] += 1
        wells[replicate, well] += 1
        flags = [isinstance(value, float) for value in values]
        complete_tracks[replicate] += int(all(flags))
        last_frame_present[replicate] += int(flags[-1])
        if not all(flags[:MINIMUM_PREFIX_FRAMES]):
            continue
        prefix[replicate] += 1
        scored = False
        for origin in origins:
            available = sum(flags[origin + 1:origin + 1 + HORIZON])
            if flags[origin] and available:
                scored = True
                windows[replicate] += 1
                by_origin[replicate, origin] += 1
                points[replicate] += available
        cells[replicate] += int(scored)
    if rows != {1: 27833, 2: 27129, 3: 16497} or len(wells) != 242:
        raise ValueError("The input does not match the full published MCF10A workbook cohort")
    return {
        "source_id": "S09",
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "Published MCF10A ERK workbook coverage under a 15-hour observed-prefix requirement.",
        "content_sha256": {path.name: hash_file(path) for path in (trace, index)},
        "clock": {"paper": "https://doi.org/10.1038/s41467-025-58348-7", "frames": FRAMES,
                  "frame_minutes": FRAME_MINUTES, "relative_to_first_frame": True,
                  "evidence": "Six-minute intervals in Methods and 190 ordered frames in Fig. 3 and the workbook."},
        "window_audit": {
            "minimum_consecutive_observed_frames_from_start": MINIMUM_PREFIX_FRAMES,
            "minimum_prefix_duration_minutes": (MINIMUM_PREFIX_FRAMES - 1) * FRAME_MINUTES,
            "inference_history_frames": HISTORY,
            "forecast_horizon_frames": HORIZON,
            "forecast_horizon_minutes": HORIZON * FRAME_MINUTES,
            "forecast_origins_minutes": [origin * FRAME_MINUTES for origin in origins],
            "split_unit": "Replicate",
            "within_split_group": "Well of Origin",
            "replicate_counts": [
                {"replicate": replicate, "released_cells": rows[replicate],
                 "released_wells": sum(group == replicate for group, _ in wells),
                 "complete_tracks": complete_tracks[replicate],
                 "cells_with_last_frame": last_frame_present[replicate],
                 "cells_with_required_prefix": prefix[replicate], "scored_cells": cells[replicate],
                 "scored_windows": windows[replicate], "observed_future_points": points[replicate],
                 "scored_windows_by_origin": [by_origin[replicate, origin] for origin in origins]}
                for replicate in sorted(rows)
            ],
        },
        "remaining_audit": [
            "Verify the full upstream archives separately.",
            "Review author code for whole-record calibration, filtering or smoothing before freezing controlled A1.",
            "Audit the additional three cell lines in the cancer cohort.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbooks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.workbooks)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result["window_audit"], indent=2))


if __name__ == "__main__":
    main()
