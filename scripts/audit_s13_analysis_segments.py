"""Link released S13 MATLAB analysis segments to the original Excel ratio traces."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import openpyxl
from scipy.io import loadmat

from acquire_share import atomic_json, verify
from audit_s13_workbooks import inspect_sheet


MATLAB_PACKAGE = "Scripts_and_analysis_tools.zip"
MATLAB_PACKAGE_PIN = "md5:b07d0d93eb15c7ac6cdbf812dfefe080"
SEGMENTS_BY_START = {}
CLOCK_TOLERANCE_SECONDS = 0.0005
RATIO_TOLERANCE = 1e-8


def load_segments(path):
    segments = {}
    with ZipFile(path) as package:
        for name in package.namelist():
            member = Path(name)
            if member.suffix != ".mat" or not member.name.startswith("pointData_"):
                continue
            curve = loadmat(BytesIO(package.read(name)), variable_names=["curve"]).get("curve")
            if (curve is not None and curve.ndim == 2 and curve.shape[1] == 2 and len(curve) > 1
                    and np.isfinite(curve).all()):
                segments[name] = curve
    return segments


def index_segments(segments):
    by_start = defaultdict(list)
    for name, curve in segments.items():
        for multiplier in (1, 60):
            clock = curve[:, 0] * multiplier
            by_start[round(clock[0] * 1000)].append((name, multiplier, clock, curve[:, 1]))
    return by_start


def init_worker(segments):
    global SEGMENTS_BY_START
    SEGMENTS_BY_START = index_segments(segments)


def align_sheet(sheet):
    regions, clocks, values, _ = inspect_sheet(sheet, require_frame=False)
    times = np.asarray([float("nan") if stamp is None else stamp for _, stamp, _ in clocks])
    ratios = np.asarray(values, dtype=float)
    matches, clock_matches = [], set()
    for start, stamp in enumerate(times):
        if not np.isfinite(stamp):
            continue
        for name, multiplier, segment_clock, segment_ratio in SEGMENTS_BY_START.get(round(stamp * 1000), ()):
            end = start + len(segment_clock)
            if end > len(times) or not np.allclose(times[start:end], segment_clock, rtol=0, atol=CLOCK_TOLERANCE_SECONDS):
                continue
            clock_matches.add(name)
            movies = {movie for movie, _, _ in clocks[start:end]}
            if len(movies) != 1 or not all(isinstance(movie, str) and movie for movie in movies):
                continue
            errors = np.max(np.abs(ratios[start:end] - segment_ratio[:, None]), axis=0)
            for col in np.flatnonzero(errors <= RATIO_TOLERANCE):
                matches.append({"segment": name, "movie": next(iter(movies)), "roi": regions[col],
                                "start_seconds": float(times[start]), "end_seconds": float(times[end - 1]),
                                "frames": len(segment_clock), "matlab_clock_seconds_multiplier": multiplier,
                                "max_ratio_residual": float(errors[col]), "sheet": sheet.title})
    return matches, clock_matches


def inspect_workbook(task):
    archive, member = task
    with ZipFile(archive) as package:
        workbook = openpyxl.load_workbook(BytesIO(package.read(member)), read_only=True, data_only=True)
    matches, clock_matches, skipped = [], set(), []
    try:
        for name in workbook.sheetnames:
            if not name.casefold().startswith("excel_fura_ratio"):
                continue
            try:
                found, clocks = align_sheet(workbook[name])
            except (ValueError, StopIteration) as error:
                skipped.append({"sheet": name, "reason": str(error)})
                continue
            matches.extend({"workbook": member, **row} for row in found)
            clock_matches.update(clocks)
    finally:
        workbook.close()
    return matches, clock_matches, skipped


def report(store, workers):
    original = store / "payload/data/raw/S13/raw_data.zip"
    manifests = store / "payload/data/manifests"
    receipt = json.loads((manifests / "S13.completion-verification.json").read_text())
    file, = receipt["files"]
    digest = verify(original, file)
    if receipt["status"] != "acquired" or digest != file["sha256"]:
        raise ValueError("S13 segment audit requires the verified Dryad ZIP")
    workbooks = json.loads((manifests / "S13.raw-workbook-audit.json").read_text())
    if workbooks["archive_sha256"] != digest:
        raise ValueError("S13 workbook inventory and archive differ")
    matlab = store / "source-audit/S13" / MATLAB_PACKAGE
    matlab_sha256 = verify(matlab, {"bytes": 4781530, "upstream_checksum": MATLAB_PACKAGE_PIN})
    if matlab_sha256 is None:
        raise ValueError("S13 MATLAB analysis archive differs from the official Zenodo release")
    segments = load_segments(matlab)
    if not segments:
        raise ValueError("No finite pointData curves in the verified S13 MATLAB archive")
    tasks = [(original, workbook["file"]) for workbook in workbooks["workbooks"]]
    associations, matched_clocks, skipped_sheets = defaultdict(list), set(), {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(segments,)) as pool:
        for i, (task, (matches, clocks, skipped)) in enumerate(zip(tasks, pool.map(inspect_workbook, tasks), strict=True), 1):
            matched_clocks.update(clocks)
            for row in matches:
                associations[row["segment"]].append(row)
            if skipped:
                skipped_sheets[task[1]] = skipped
            if i % 15 == 0:
                print(f"Compared MATLAB curves with {i}/{len(tasks)} S13 workbooks", flush=True)

    sources = {name: {(row["workbook"], row["movie"], row["roi"], row["start_seconds"], row["end_seconds"])
                      for row in rows} for name, rows in associations.items()}
    uniquely_mapped = [next(iter(items)) for items in sources.values() if len(items) == 1]
    unique_by_workbook = Counter(item[0] for item in uniquely_mapped)
    intervals = {(member, movie, start, end) for member, movie, _, start, end in uniquely_mapped}
    return {"source": "S13", "status": "analysis_segment_provenance_audit", "raw_archive_sha256": digest,
            "matlab_archive_sha256": matlab_sha256, "matlab_package": MATLAB_PACKAGE,
            "time_tolerance_seconds": CLOCK_TOLERANCE_SECONDS, "ratio_tolerance": RATIO_TOLERANCE,
            "counts": {"finite_segments": len(segments), "workbooks_examined": len(tasks),
                       "segments_with_clock_match": len(matched_clocks), "segments_with_clock_and_ratio_match": len(sources),
                       "segments_with_unique_source_trace": sum(unique_by_workbook.values()),
                       "segments_with_multiple_source_traces": sum(len(items) > 1 for items in sources.values()),
                       "workbooks_with_unique_source_trace": len(unique_by_workbook),
                       "distinct_movie_roi_pairs_from_unique_segments": len({item[:3] for item in uniquely_mapped}),
                       "distinct_analysis_intervals_from_unique_segments": len(intervals),
                       "skipped_ratio_sheets": sum(len(sheets) for sheets in skipped_sheets.values())},
            "uniquely_mapped_segments_by_workbook": dict(sorted(unique_by_workbook.items())),
            "matched_segments": dict(sorted(associations.items())), "skipped_ratio_sheets": skipped_sheets,
            "scope": "Analysis interval endpoints and raw trace identity. Animal assignments and stimulus change times require separate records."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = report(args.store.resolve(), args.workers)
    atomic_json(args.store / "payload/data/manifests/S13.analysis-segment-audit.json", result)
    print(json.dumps(result["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
