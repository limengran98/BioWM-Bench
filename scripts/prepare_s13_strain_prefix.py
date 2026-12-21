"""Freeze the S13 candidate that holds out complete explicitly named strains."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import openpyxl

from audit_s13_movie_calendar import RAW_SHA256, report
from audit_s13_workbooks import inspect_sheet
from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.o02_benchmark import file_sha256, write_array
from biowm.prefix_forecast import HISTORY, HORIZON


VARIANT = "islet_observed_frames_leave_strain_out_candidate_v1"
MAX_GAP_FACTOR = 1.5


def read_segments(job):
    raw, row = job
    seen, output = set(), []
    with ZipFile(raw) as source:
        content = source.read(row["file"])
    book = openpyxl.load_workbook(BytesIO(content), read_only=True, data_only=True)
    try:
        for pair in row["pairs"].values():
            if not (pair["matching_clocks"] and pair["matching_roi_columns"]):
                continue
            ids, clock, bound, _ = inspect_sheet(book[pair["sheets"]["bound"]])
            other_ids, other_clock, free, _ = inspect_sheet(book[pair["sheets"]["free"]])
            if (ids, clock) != (other_ids, other_clock) or len(ids) != pair["roi_count"] or len(clock) != pair["rows"]:
                raise ValueError(f"S13 paired source axes changed in {row['file']}")
            b, f = np.asarray(bound, dtype=np.float64), np.asarray(free, dtype=np.float64)
            ratios = np.divide(b, f, out=np.full_like(b, np.nan), where=np.isfinite(b) & np.isfinite(f) & (f != 0))
            ratios[~np.isfinite(ratios)] = np.nan
            locations = {}
            for i, (movie, stamp, frame) in enumerate(clock):
                if movie and stamp is not None and frame is not None:
                    locations.setdefault(movie, []).append(i)
            for native in pair["clock"]["movies"]:
                movie = native["movie"]
                indices = np.asarray(locations[movie])
                if movie in seen or len(indices) != native["frames"]:
                    raise ValueError(f"S13 repeats a movie or its audited row count changed in {row['file']}")
                seen.add(movie)
                stamps, frames = np.asarray([[clock[i][1], clock[i][2]] for i in indices]).T
                dt = np.diff(stamps)
                breaks = np.flatnonzero((np.diff(indices) != 1) | (np.diff(frames) != 1) | (dt <= 0) |
                                        (dt > MAX_GAP_FACTOR * native["median_step_seconds"])) + 1
                for section in np.split(np.arange(len(indices)), breaks):
                    if len(section) >= HISTORY + HORIZON:
                        output.append((movie, np.asarray(ids), stamps[section], ratios[indices[section]].T.astype(np.float32)))
    finally:
        book.close()
    return output


def prepare(payload, supplemental, output, workers):
    calendars = report(payload, supplemental)
    if calendars["status"] != "source_audit_pending":
        raise ValueError("S13 candidate must cite its audited archive scope")
    write_json(output / "calendar-audit.json", calendars, freeze=True)
    manifests = payload / "data/manifests"
    raw = Path(read_document(manifests / "S13.json")["files"][0]["path"])
    audit = read_document(manifests / "S13.raw-workbook-audit.json")
    workbooks = {Path(row["file"]).name: row for row in audit["workbooks"]}
    selected = sorted((row["workbook"], strain, row["native_movie_date"])
                      for strain, group in calendars["strain_name_screen"].items() for row in group)
    days = {strain: {day for _, label, day in selected if label == strain} for strain in calendars["strain_name_screen"]}
    if sum(map(len, days.values())) != len(set.union(*days.values())):
        raise ValueError("The S13 held-out strains share a native acquisition date")
    segments = []
    tasks = ((raw, workbooks[name]) for name, _, _ in selected)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (name, strain, date), measured in zip(selected, pool.map(read_segments, tasks), strict=True):
            for index, (movie, ids, seconds, values) in enumerate(measured):
                key = f"recording-{len(segments) + 1}"
                path = output / f"{key}.npz"
                write_array(path, roi_ids=ids, seconds=seconds, values=values)
                starts = np.arange(HISTORY - 1, len(seconds) - HORIZON, HORIZON)
                durations = seconds[starts + HORIZON] - seconds[starts]
                segments.append({"file": path.name, "sha256": file_sha256(path), "workbook": name,
                                 "strain": strain, "date": date, "movie": movie, "segment_index": index,
                                 "roi_columns": len(ids), "frames": len(seconds), "clock_origins": len(starts),
                                 "possible_horizon_seconds": [float(durations.min()), float(durations.max())]})
            print(f"S13 read {name}: {len(measured)} continuous segments", flush=True)
    if {row["strain"] for row in segments} != set(days) or {row["workbook"] for row in segments} != {x[0] for x in selected}:
        raise ValueError("S13 continuous-frame evidence must retain all screened workbooks and strains")
    write_json(output / "run-spec.json", {"source": "S13", "task": "A1", "variant": VARIANT, "status": "candidate",
               "raw_archive_sha256": RAW_SHA256, "calendar_audit_sha256": file_sha256(output / "calendar-audit.json"),
               "history_frames": HISTORY, "target_frames": HORIZON, "stride_frames": HORIZON,
               "clock": "Consecutive native frames within a movie. Preserve observed timestamps and break at missing frame numbers or clock gaps.",
               "max_clock_gap_factor": MAX_GAP_FACTOR, "ratio": "Uncorrected bound/free channel ratio on identical recorded ROI axes.",
               "holdout": "Every included movie of a single explicitly named strain; disjoint native acquisition dates.",
               "strains": {strain: sorted(date) for strain, date in days.items()}, "segments": segments,
               "eligibility": "An observed ratio at the forecast origin. Missing target ratios affect scoring only."}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--supplemental", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "run-spec.json").is_file():
            plan = read_document(output / "run-spec.json")
            if (plan["variant"] != VARIANT or file_sha256(output / "calendar-audit.json") != plan["calendar_audit_sha256"]
                    or any(file_sha256(output / s["file"]) != s["sha256"] for s in plan["segments"])):
                raise ValueError("Saved S13 candidate inputs differ from the frozen plan")
        else:
            prepare(args.payload.resolve(), args.supplemental.resolve(), output, args.workers)


if __name__ == "__main__":
    main()
