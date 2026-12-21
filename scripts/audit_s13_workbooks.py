"""Audit S13 ROI identities and recorded clocks in both raw fluorescence channels."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
from statistics import median
from zipfile import BadZipFile, ZipFile

import openpyxl

from acquire_share import atomic_json, local_checksum


ROI = re.compile(r"^\s*#\s*(\d+)(?:\s*\([^)]+\))?\s*$")
CHANNEL = re.compile(r"^fura_(bound|free)(.*)$", re.IGNORECASE)
ANIMAL_COLUMNS = re.compile(r"animal|mouse|donor", re.IGNORECASE)
INDEX = "raw_data/raw_data_index.xlsx"
FREE_CHANNEL_ALIAS_WORKBOOK = "Exp2_7.7.21_PWKM6DirN_PWKM7DiRP.xlsx"
FREE_CHANNEL_ALIAS = "Fura_ratio"


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value):
        return value
    return None


def inspect_sheet(sheet, *, require_frame=True):
    rows = iter(sheet.values)
    labels = tuple(str(value).strip() for value in next(rows))
    stamp = labels.index("Time [s]")
    movie = labels.index("Name")
    frame = labels.index("ND.T") if require_frame or "ND.T" in labels else None
    regions = {index: int(match[1]) for index, label in enumerate(labels) if (match := ROI.fullmatch(label))}
    if not regions or len(regions) != len(set(regions.values())):
        raise ValueError(f"Invalid ROI header in {sheet.title}")
    clocks, intensity = [], []
    for row in rows:
        if not any(value is not None for value in row):
            continue
        coordinates = [row[index] if index is not None and index < len(row) else None for index in (movie, stamp, frame)]
        clocks.append((coordinates[0], number(coordinates[1]), number(coordinates[2])))
        intensity.append(tuple(number(row[index]) if index < len(row) else None for index in regions))
    if not clocks:
        raise ValueError(f"No measurements in {sheet.title}")
    return tuple(regions.values()), clocks, intensity, [label for label in labels if ANIMAL_COLUMNS.search(label)]


def clock_summary(clocks):
    points = defaultdict(list)
    for name, stamp, frame in clocks:
        if name and stamp is not None and frame is not None:
            points[str(name)].append((stamp, frame))
    step_counts = []
    for movie, rows in sorted(points.items()):
        times, frames = zip(*rows, strict=True)
        steps = [b - a for a, b in zip(times, times[1:])]
        positive = [step for step in steps if step > 0]
        center = median(positive) if positive else None
        step_counts.append({"movie": movie, "frames": len(rows), "median_step_seconds": center,
                            "nonincreasing_steps": len(steps) - len(positive),
                            "repeated_frame_ids": len(frames) - len(set(frames)),
                            "gaps_over_1_5_median": sum(step > 1.5 * center for step in steps) if center else 0})
    return {"rows_without_clock_or_identity": len(clocks) - sum(len(rows) for rows in points.values()),
            "movies": step_counts}


def unique_frames(clocks, intensities):
    frames = {}
    repeats = conflicts = 0
    for key, values in zip(clocks, intensities, strict=True):
        if key in frames:
            if frames[key] == values:
                repeats += 1
            else:
                conflicts += 1
        else:
            frames[key] = values
    return frames, repeats, conflicts


def check_free_channel_alias(book, roi, clocks, bound, free):
    free_sheet = book[FREE_CHANNEL_ALIAS]
    roi_headers = [str(label).strip() for label in next(iter(free_sheet.values))
                   if label and ROI.fullmatch(str(label))]
    ratio_roi, ratio_clock, ratios, _ = inspect_sheet(book["Excel_fura_ratio"])
    if ((ratio_roi, ratio_clock) != (roi, clocks) or len(roi_headers) != len(roi)
            or any(not label.endswith("(488)") for label in roi_headers)):
        raise ValueError("The Fura_ratio sheet does not match the workbook's 488-channel ROI and time axes")
    compared, max_delta = 0, 0.0
    for left, right, ratio in zip(bound, free, ratios, strict=True):
        for b, f, observed in zip(left, right, ratio, strict=True):
            if b is None or f is None or f == 0:
                continue
            if observed is None:
                raise ValueError("The Fura_ratio sheet lacks a finite cached Excel ratio for a measured pair")
            compared += 1
            max_delta = max(max_delta, abs(b / f - observed))
    if not compared or max_delta > 1e-9:
        raise ValueError("The Fura_ratio sheet does not reproduce the cached Excel ratios")
    return {"verified_488_roi_columns": len(roi), "cached_ratios_checked": compared,
            "max_absolute_ratio_residual": max_delta}


def audit_pair(book, sheets):
    bound_roi, bound_clock, bound, bound_animal = inspect_sheet(book[sheets["bound"]])
    free_roi, free_clock, free, free_animal = inspect_sheet(book[sheets["free"]])
    agree = bound_roi == free_roi and bound_clock == free_clock
    valid = sum(x is not None and y is not None and y != 0
                for left, right in zip(bound, free, strict=True)
                for x, y in zip(left, right, strict=True)) if agree else None
    result = {"sheets": sheets, "matching_clocks": bound_clock == free_clock, "matching_roi_columns": bound_roi == free_roi,
              "roi_count": len(bound_roi), "rows": len(bound_clock), "valid_raw_channel_pairs": valid,
              "possible_animal_columns": sorted(set(bound_animal + free_animal)), "clock": clock_summary(bound_clock)}
    if sheets["free"] == FREE_CHANNEL_ALIAS:
        if not agree:
            raise ValueError("The Fura_ratio and bound-channel ROI or time axes differ")
        result["free_channel_alias_check"] = check_free_channel_alias(book, bound_roi, bound_clock, bound, free)
    if bound_roi == free_roi and bound_clock != free_clock:
        left, left_repeats, left_conflicts = unique_frames(bound_clock, bound)
        right, right_repeats, right_conflicts = unique_frames(free_clock, free)
        result["alignment_audit"] = {"bound_rows": len(bound_clock), "free_rows": len(free_clock),
                                     "shared_frame_keys": sum(None not in key for key in left.keys() & right.keys()),
                                     "only_bound_frame_keys": sorted(left.keys() - right.keys(), key=str),
                                     "only_free_frame_keys": sorted(right.keys() - left.keys(), key=str),
                                     "identical_bound_duplicates": left_repeats, "identical_free_duplicates": right_repeats,
                                     "conflicting_bound_duplicates": left_conflicts, "conflicting_free_duplicates": right_conflicts}
    return result


def inspect_workbook(task):
    archive, name, expected = task
    with ZipFile(archive) as package:
        item = package.getinfo(name)
        book = openpyxl.load_workbook(BytesIO(package.read(item)), read_only=True, data_only=True)
    try:
        pairs = defaultdict(dict)
        for title in book.sheetnames:
            if match := CHANNEL.fullmatch(title):
                pairs[match[2].casefold()][match[1].lower()] = title
        if PurePosixPath(name).name == FREE_CHANNEL_ALIAS_WORKBOOK and FREE_CHANNEL_ALIAS in book.sheetnames:
            if "free" in pairs[""]:
                raise ValueError("S13 workbook has both a named free channel and its known alias")
            pairs[""]["free"] = FREE_CHANNEL_ALIAS
        summary = {"file": name, "bytes": item.file_size, "index_date": expected["date"],
                   "index_size_match": expected["bytes"] == item.file_size, "pairs": {}, "unpaired_sheets": [], "errors": []}
        for suffix, sheets in sorted(pairs.items()):
            if set(sheets) != {"bound", "free"}:
                summary["unpaired_sheets"].extend(sheets.values())
                continue
            try:
                summary["pairs"][suffix] = audit_pair(book, sheets)
            except (OSError, ValueError, StopIteration, BadZipFile) as error:
                summary["errors"].append({"sheets": sheets, "reason": str(error)})
        return summary
    finally:
        book.close()


def published_index(package):
    book = openpyxl.load_workbook(BytesIO(package.read(INDEX)), read_only=True, data_only=True)
    try:
        rows = iter(book["NIS_output_files"].values)
        assert tuple(next(rows))[:3] == ("Date created and experiment performed on", "Bytes", "name")
        result = {}
        for stamp, size, filename, *_ in rows:
            if not filename:
                continue
            day = stamp.date().isoformat() if isinstance(stamp, datetime) else str(stamp)
            if filename in result or not isinstance(size, int):
                raise ValueError(f"Invalid S13 indexed workbook: {filename}")
            result[filename] = {"date": day, "bytes": size}
        return result
    finally:
        book.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    store = args.store.resolve()
    manifests = store / "payload/data/manifests"
    receipt = json.loads((manifests / "S13.completion-verification.json").read_text())
    evidence, = receipt["files"]
    source = store / "payload/data/raw/S13/raw_data.zip"
    if (receipt["status"] != "acquired" or source.stat().st_size != evidence["bytes"]
            or local_checksum(source, evidence["upstream_checksum"])[0] != evidence["sha256"]):
        raise ValueError("S13 workbook audit requires the verified Dryad archive")
    with ZipFile(source) as package:
        expected = published_index(package)
        names = {PurePosixPath(name).name: name for name in package.namelist()
                 if str(PurePosixPath(name).parent) == "raw_data/NIS_output_files" and name.endswith(".xlsx")}
    if set(expected) != names.keys():
        raise ValueError(f"S13 workbook names and publisher index differ: {set(expected) ^ names.keys()}")
    tasks = [(source, names[name], item) for name, item in sorted(expected.items())]
    reports = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for row in workers.map(inspect_workbook, tasks):
            reports.append(row)
            if len(reports) % 10 == 0:
                print(f"Audited {len(reports)}/{len(tasks)} S13 workbooks", flush=True)
    raw = [(row["file"], data) for row in reports for suffix, data in row["pairs"].items() if "bkgrd" not in suffix]
    dates = Counter(row["index_date"] for row in reports)
    movies = defaultdict(set)
    for file, data in raw:
        for movie in data["clock"]["movies"]:
            movies[movie["movie"]].add(file)
    counts = {"indexed_workbooks": len(expected), "workbooks": len(reports), "indexed_dates": len(dates),
              "reported_sizes_matched": sum(row["index_size_match"] for row in reports),
              "raw_dual_channel_pairs": len(raw),
              "pairs_with_identical_time_and_roi_axes": sum(data["matching_clocks"] and data["matching_roi_columns"]
                                                           for _, data in raw),
              "pairs_with_animal_columns": sum(bool(data["possible_animal_columns"]) for _, data in raw),
              "pairs_with_verified_free_channel_alias": sum("free_channel_alias_check" in data for _, data in raw),
              "movie_labels_shared_across_workbooks": sum(len(names) > 1 for names in movies.values()),
              "valid_raw_frame_roi_pairs_on_matching_axes": sum(data["valid_raw_channel_pairs"] or 0 for _, data in raw),
              "sheet_pair_errors": sum(len(row["errors"]) for row in reports)}
    report = {"source": "S13", "status": "source_audit_pending", "archive_sha256": evidence["sha256"],
              "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reader": openpyxl.__version__,
              "counts": counts, "workbooks_per_publisher_date": dict(sorted(dates.items())), "workbooks": reports}
    atomic_json(manifests / "S13.raw-workbook-audit.json", report)
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
