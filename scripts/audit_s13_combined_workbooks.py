"""Trace each row of S13's stitched ratio sheets to a native movie frame."""

import argparse
from collections import Counter
from contextlib import closing
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
import re
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.utils.cell import column_index_from_string

from acquire_share import local_checksum
from audit_s13_workbooks import ROI, number
from audit_s13_analysis_segments import CLOCK_TOLERANCE_SECONDS, RATIO_TOLERANCE


ARCHIVE_DIGEST = "35d9e5179eec87933d2c8a68f7d12b17d4047574b41c8614aa09328ee1930f76"
COMBINED = "Excel_fura_ratio_combined"
FORMULA = re.compile(r"^='?([A-Za-z0-9_]+)'?!\$?([A-Z]+)\$?(\d+)/'?([A-Za-z0-9_]+)'?!\$?([A-Z]+)\$?(\d+)$")


def read_sheet(sheet):
    rows = iter(sheet.values)
    labels = tuple(str(label).strip() for label in next(rows))
    clock = tuple(labels.index(label) for label in ("Name", "Time [s]", "ND.T"))
    coords = {index: int(match[1]) for index, label in enumerate(labels) if (match := ROI.fullmatch(label))}
    if not coords or len(coords) != len(set(coords.values())):
        raise ValueError(f"Invalid ROI headers in {sheet.title}")
    entries = {line: row for line, row in enumerate(rows, 2) if any(value is not None for value in row)}
    return clock, coords, entries


def identity(row, clock):
    name, seconds, frame = (row[index] for index in clock)
    if not isinstance(name, str) or not name or number(seconds) is None or number(frame) is None or int(frame) != frame:
        raise ValueError("Invalid movie, time or frame number")
    return name, seconds, int(frame)


def source_ratios(book):
    ratios = {}
    for bound in book.sheetnames:
        if not bound.startswith("Fura_bound_"):
            continue
        free = bound.replace("Fura_bound_", "Fura_free_", 1)
        b_clock, b_coords, b_rows = read_sheet(book[bound])
        f_clock, f_coords, f_rows = read_sheet(book[free])
        if b_coords != f_coords or b_rows.keys() != f_rows.keys():
            raise ValueError(f"Channel axes differ for {bound}/{free}")
        for line, row in b_rows.items():
            origin = identity(row, b_clock)
            if origin != identity(f_rows[line], f_clock):
                raise ValueError(f"Native times differ in {bound}/{free} row {line}")
            values = {region: row[col] / f_rows[line][col] for col, region in b_coords.items()}
            ratios[bound, free, line] = origin, values, b_coords
    return ratios


def formula_source(values, coords, ratios):
    sources = set()
    for col, region in coords.items():
        match = FORMULA.fullmatch(values[col])
        if not match:
            raise ValueError("Unsupported combined-sheet ratio formula")
        bound, b_col, b_row, free, f_col, f_row = match.groups()
        source = bound, free, int(b_row)
        if b_col != f_col or b_row != f_row or ratios[source][2].get(column_index_from_string(b_col) - 1) != region:
            raise ValueError("The ratio formula points to a different ROI or frame")
        sources.add(source)
    if len(sources) != 1:
        raise ValueError("A combined row mixes channels from multiple native frames")
    return next(iter(sources))


def residual(observed, expected):
    return max(abs(value - expected[region]) for region, value in observed.items())


def audit_book(data):
    with (closing(load_workbook(BytesIO(data), read_only=True, data_only=False)) as formulas,
          closing(load_workbook(BytesIO(data), read_only=True, data_only=True)) as values):
        clock, coords, combined = read_sheet(formulas[COMBINED])
        cache_clock, cache_coords, cached = read_sheet(values[COMBINED])
        if (clock, coords, combined.keys()) != (cache_clock, cache_coords, cached.keys()):
            raise ValueError("The cached Excel ratio axes differ from the formulas")
        raws = source_ratios(values)
    info = []
    counts = Counter()
    displayed_keys = {}
    largest = 0.0
    for line, row in combined.items():
        shown = identity(cached[line], clock)
        observed = {region: number(cached[line][col]) for col, region in coords.items()}
        if any(value is None for value in observed.values()):
            raise ValueError(f"Invalid cached ratios in Excel row {line}")
        if all(isinstance(row[col], str) and row[col].startswith("=") for col in coords):
            source = formula_source(row, coords, raws)
            counts["formula_ratio_cells"] += len(coords)
        else:
            if any(number(row[col]) is None for col in coords):
                raise ValueError(f"Mixed or missing formula and copied ratios in Excel row {line}")
            matches = [key for key, (origin, ratios, _) in raws.items() if (origin[0], origin[2]) == (shown[0], shown[2])
                       and residual(observed, ratios) <= RATIO_TOLERANCE]
            if len(matches) != 1:
                raise ValueError(f"Copied ratios in Excel row {line} have {len(matches)} native matches")
            source = matches[0]
            counts["copied_ratio_cells"] += len(coords)
        raw, expected, _ = raws[source]
        error = residual(observed, expected)
        if error > RATIO_TOLERANCE:
            raise ValueError(f"Cached ratios differ from native 405/488 in Excel row {line}")
        largest = max(largest, error)
        counts["rows"] += 1
        counts["displayed_movie_differs_from_native"] += int(shown[0] != raw[0])
        counts["displayed_time_differs_from_native"] += int(abs(shown[1] - raw[1]) > CLOCK_TOLERANCE_SECONDS)
        prior = displayed_keys.setdefault(shown, (source, observed))
        if prior[0] != source:
            counts["reused_displayed_keys_across_native_frames"] += 1
            counts["reused_displayed_keys_with_different_ratios"] += int(prior[1] != observed)
        info.append((source[:2], line, source[2], shown, raw))
    segments = []
    for pair, records in groupby(info, key=lambda row: row[0]):
        group = list(records)
        if any(b[2] != a[2] + 1 or b[4][0] != a[4][0] or b[4][2] != a[4][2] + 1 or b[4][1] <= a[4][1]
               for a, b in zip(group, group[1:])):
            raise ValueError("Expected a contiguous native segment within each paired-channel block")
        first, last = group[0], group[-1]
        segments.append({"channel_sheets": list(pair), "combined_rows": [first[1], last[1]],
                         "native_rows": [first[2], last[2]], "displayed_start_end": [first[3], last[3]],
                         "native_start_end": [first[4], last[4]]})
    counts.update({"native_segments": len(segments), "splice_boundaries": len(segments) - 1})
    return {"counts": dict(counts), "max_ratio_error": largest, "segments": segments}


def audit(archive):
    sha, _ = local_checksum(archive, "sha256:")
    if sha != ARCHIVE_DIGEST:
        raise ValueError("The raw archive does not match the official Dryad SHA-256")
    result = {}
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            if not (name.startswith("raw_data/NIS_output_files/") and name.endswith(".xlsx")):
                continue
            workbook = source.read(name)
            with ZipFile(BytesIO(workbook)) as parts:
                descriptor = fromstring(parts.read("xl/workbook.xml"))
            if any(sheet.tag.endswith("}sheet") and sheet.attrib["name"] == COMBINED for sheet in descriptor.iter()):
                result[name] = audit_book(workbook)
    totals = Counter()
    for row in result.values():
        totals.update(row["counts"])
    return {"source": "S13", "status": "source_audit_pending", "release": "https://doi.org/10.5061/dryad.j0zpc86jc",
            "archive_sha256": sha, "combined_sheet": COMBINED, "counts": dict(totals), "workbooks": result,
            "scope": "Native movie frames beneath the combined ratio worksheets. Individual animal and stimulus-event crosswalks remain unavailable."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
