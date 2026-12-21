"""Link S13 author-labelled summary rows to released movies and recorded ROI clocks."""
import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import openpyxl
from scipy.io import loadmat
import xlrd

from audit_s13_workbooks import inspect_sheet

RAW = "35d9e5179eec87933d2c8a68f7d12b17d4047574b41c8614aa09328ee1930f76"
AUTHORS = "7c02cee415bdc165ec2f254648a6953d45c840c98f27238e87a149d2491340b9"
SEGMENTS = "38913ce7958c2f344f7228d9826edd04189d7daf20a698c94fac2ee4d7996b5e"
MEAN_ATOL = 1e-9
MINIMUM_FRAMES = 10
LINKS = {
    "Exp1_4.23.21_examples.xls": "Exp1_AJF_HFD_4.23.21_DiRPAJF4_DIRNAJF5.xlsx",
    "Exp2_4.16.21_examples.xls": "AJ_M_Exp2_4.16.21.xlsx",
    "Oscillation Analysis V5/outp.mat": "Exp1_PWK_M_HFD_5.25.21.xlsx",
}


def require_sha(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected release digest for {path.name}")


def member(archive, tail):
    match, = [name for name in archive.namelist() if name.endswith("/" + tail)]
    return match


def labelled_rows(blob, name):
    if name.endswith(".xls"):
        sheet = xlrd.open_workbook(file_contents=blob).sheet_by_index(0)
        table = [sheet.row_values(i) for i in range(sheet.nrows)]
    else:
        table = loadmat(BytesIO(blob), simplify_cells=True)["outp"]

    headers = list(table[0])
    roi, summary_mean, note = [headers.index(k) for k in ("Region", "Average y value", "Notes")]
    for line, row in enumerate(table[1:], 2):
        if not isinstance(row[roi], (int, float)) or not isinstance(row[summary_mean], (int, float)):
            continue
        label = row[note]
        if isinstance(label, (str, int, float)) and label != "":
            yield line, int(row[roi]), float(row[summary_mean]), str(label)


def match_interval(clock, values, target):
    times = np.array([r[1] for r in clock], dtype=float)
    movies = np.array([r[0] for r in clock])
    cut = np.r_[0, np.cumsum(movies[1:] != movies[:-1])]
    valid = np.isfinite(values) & np.isfinite(times)
    sums = np.r_[0.0, np.cumsum(np.where(valid, values, 0))]
    invalid = np.r_[0, np.cumsum(~valid)]
    options = []
    for lo in range(len(values) - MINIMUM_FRAMES + 1):
        ends = np.arange(lo + MINIMUM_FRAMES, len(values) + 1)
        means = (sums[ends] - sums[lo]) / (ends - lo)
        valid_interval = (invalid[ends] == invalid[lo]) & (cut[ends - 1] == cut[lo])
        match = valid_interval & (abs(means - target) <= MEAN_ATOL)
        options.extend((lo, int(hi)) for hi in ends[match])
    if len(options) != 1:
        raise ValueError(f"Expected one interval match for summary row, found {len(options)}")
    return options[0]


def roi_channel(sheet):
    rois, clock, values, _ = inspect_sheet(sheet)
    keys = [(movie, time) for movie, time, _ in clock]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate movie/time keys in {sheet.title}")
    return rois, {key: np.asarray(row, dtype=float) for key, row in zip(keys, values, strict=True)}


def audit(original, tooling, segment_receipt):
    for path, digest in zip((original, tooling, segment_receipt), (RAW, AUTHORS, SEGMENTS), strict=True):
        require_sha(path, digest)
    prior = json.loads(segment_receipt.read_bytes())["matched_segments"]
    records, supporting = [], defaultdict(set)
    with ZipFile(tooling) as authors, ZipFile(original) as publish:
        for named_summary, named_workbook in LINKS.items():
            summary_member = member(authors, named_summary)
            workbook_member = member(publish, named_workbook)
            with closing(openpyxl.load_workbook(BytesIO(publish.read(workbook_member)),
                                                    read_only=True, data_only=True)) as workbook:
                rois, clock, raw_values, _ = inspect_sheet(workbook["Excel_fura_ratio"], require_frame=False)
                raw_values = np.asarray(raw_values, dtype=float)
                bound_ids, bound = roi_channel(workbook["Fura_bound"])
                free_ids, free = roi_channel(workbook["Fura_free"])
            for segment, associations in prior.items():
                for item in associations:
                    if item["workbook"] == workbook_member:
                        key = item["movie"], item["roi"], item["start_seconds"], item["end_seconds"]
                        supporting[key].add(Path(segment).name)
            for line, roi, expected, label in labelled_rows(authors.read(summary_member), named_summary):
                values = raw_values[:, rois.index(roi)]
                lo, hi = match_interval(clock, values, expected)
                movie = clock[lo][0]
                start, end = clock[lo][1], clock[hi - 1][1]
                keys = [(m, t) for m, t, _ in clock[lo:hi]]
                native_ratio = np.array([bound[key][bound_ids.index(roi)] / free[key][free_ids.index(roi)]
                                         for key in keys])
                if not np.allclose(native_ratio, values[lo:hi], atol=MEAN_ATOL, rtol=0):
                    raise ValueError("Published Excel ratio differs from independent channel quotient")
                error = abs(float(native_ratio.mean()) - expected)
                if error > MEAN_ATOL:
                    raise ValueError("The author's mean differs from the independent channel quotient")
                key = movie, roi, start, end
                records.append({
                    "summary": named_summary, "summary_row": line, "label": label,
                    "workbook": named_workbook, "movie": movie, "roi": roi,
                    "first_sample_seconds": start, "last_sample_seconds": end,
                    "sample_count": hi - lo, "absolute_native_mean_error": error,
                    "independent_author_segment_files": sorted(supporting[key]),
                })

    by_movie = defaultdict(set)
    for row in records:
        by_movie[row["movie"]].add((row["first_sample_seconds"], row["last_sample_seconds"], row["label"]))
    shared_boundaries = sum(
        end == next_start
        for intervals in by_movie.values()
        for (_, end, _), (next_start, _, _) in zip(sorted(intervals), sorted(intervals)[1:])
    )
    return {
        "source": "S13",
        "release": "https://doi.org/10.5061/dryad.j0zpc86jc",
        "author_analysis_package": "https://doi.org/10.5281/zenodo.6540721",
        "raw_archive_sha256": RAW, "author_analysis_sha256": AUTHORS, "existing_segment_audit_sha256": SEGMENTS,
        "mean_search_absolute_tolerance": MEAN_ATOL,
        "minimum_frames_per_searched_interval": MINIMUM_FRAMES,
        "labelled_rows_independently_reproduced_from_two_channels": len(records),
        "labelled_rows_also_supported_by_pointdata": sum(bool(r["independent_author_segment_files"]) for r in records),
        "distinct_movies": len(by_movie),
        "distinct_labelled_movie_intervals": sum(map(len, by_movie.values())),
        "adjacent_distinct_label_intervals_sharing_boundary_sample": shared_boundaries,
        "rows": records,
        "decision": (
            "The three author example exports recover labels for these analysis intervals. "
            "The boundaries identify samples used in the summaries. The published workbook "
            "and example exports lack fluid-switch event times and per-ROI animal assignments."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("tooling", type=Path)
    parser.add_argument("segment_receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.original, args.tooling, args.segment_receipt), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
