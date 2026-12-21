"""Check S10 acquisition grouping and the native-frame support of archived prefixes."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np
from scipy.io import loadmat
from scipy.linalg import qr


SCALED_TOLERANCE = 1e-9
EXPORT_FRAMES_PER_HOUR = 12


def selector(values):
    raw = values.strip()
    if limits := re.fullmatch(r"(\d+)\s*:\s*(\d+)", raw):
        first, last = map(int, limits.groups())
        if first <= last:
            return set(range(first, last + 1))
    elif re.fullmatch(r"\[\s*[\d\s,]+\]|\d+", raw):
        return set(map(int, re.findall(r"\d+", raw)))
    raise ValueError(f"Unrecognized acquisition selector: {raw!r}")


def groups(registry, selected):
    sources = defaultdict(list)
    for recording, row in registry.items():
        if row["Image path"].strip():
            source = PurePosixPath(row["Image path"].strip())
            sources[source].append(recording)
    groups = []
    for members in sources.values():
        current = sorted(selected & set(members))
        if not current:
            continue
        fields = {i: selector(registry[i]["xy"]) for i in members}
        frames = {i: selector(registry[i]["t"]) for i in members}
        overlapping = [[a, b] for a, b in combinations(sorted(members), 2)
                       if fields[a] & fields[b] and frames[a] & frames[b]]
        groups.append({
            "selected_recordings": current,
            "selected_requested_fields": sum(len(fields[i]) for i in current),
            "additional_registry_recordings": sorted(set(members) - selected),
            "pairs_requesting_same_field_and_frame": overlapping,
        })
    groups.sort(key=lambda group: group["selected_recordings"][0])
    if {i for group in groups for i in group["selected_recordings"]} != selected:
        raise ValueError("A selected recording does not have a published image source")
    return groups


def compare_date_groups(source_groups, recordings):
    cohorts = {
        "archived_mat": {int(i) for i, row in recordings.items() if row["mat_trajectory_rows"] is not None},
        "paper_main_table": {int(i) for i, row in recordings.items() if row["in_main_paper_table"]},
        "combined": set(map(int, recordings)),
    }
    result = {}
    for cohort, selected in cohorts.items():
        by_day = defaultdict(set)
        for recording in sorted(selected):
            by_day[recordings[str(recording)]["date"]].add(recording)
        by_directory = [selected.intersection(group["selected_recordings"]) for group in source_groups]
        by_directory = [members for members in by_directory if members]
        result[cohort] = {
            "recordings": len(selected),
            "acquisition_dates": len(by_day),
            "image_directories": len(by_directory),
            "identical_partitions": {frozenset(rows) for rows in by_day.values()}
            == {frozenset(rows) for rows in by_directory},
        }
    return result


def interpolation_matrix(native_rate, count):
    stride = native_rate / EXPORT_FRAMES_PER_HOUR
    rows = np.arange(count)
    left, numerator = np.divmod(rows * stride.numerator, stride.denominator)
    right = left + (numerator != 0)
    weight = numerator / stride.denominator
    matrix = np.zeros((count, right[-1] + 1))
    matrix[rows, left] = 1 - weight
    matrix[rows, right] += weight
    return matrix, right.tolist()


def consistency(signals, matrix):
    masks, assignment = np.unique(np.isfinite(signals), axis=0, return_inverse=True)
    counts = Counter()
    largest = 0.0
    for index, mask in enumerate(masks):
        measured = signals[assignment == index][:, mask]
        if not mask.any():
            counts["rows_without_constraints"] += len(measured)
            continue
        basis, triangular, _ = qr(matrix[mask], pivoting=True)
        diagonal = np.abs(np.diag(triangular))
        rank = int(np.count_nonzero(diagonal > diagonal.max() * max(matrix.shape) * np.finfo(float).eps))
        if rank == measured.shape[1]:
            counts["rows_without_constraints"] += len(measured)
            continue
        image = basis[:, :rank]
        residual = measured - (measured @ image) @ image.T
        scaled = np.max(np.abs(residual), axis=1) / np.maximum(np.max(np.abs(measured), axis=1), 1.0)
        counts["rows_compared"] += len(measured)
        counts["rows_matching"] += int(np.count_nonzero(scaled <= SCALED_TOLERANCE))
        largest = max(largest, float(scaled.max()))
    return {
        **{k: counts[k] for k in ("rows_compared", "rows_matching", "rows_without_constraints")},
        "maximum_scaled_reconstruction_error": largest,
    }


def audit(registry_csv, archive_mat, previous_receipt):
    previous = json.loads(previous_receipt.read_text())
    content = registry_csv.read_bytes()
    if sha256(content).hexdigest() != previous["registry_sha256"]:
        raise ValueError("Registry snapshot does not match the acquisition-date audit")
    if sha256(archive_mat.read_bytes()).hexdigest() != previous["mat_sha256"]:
        raise ValueError("MAT archive does not match the acquisition-date audit")
    registry = {}
    for row in csv.DictReader(StringIO(content.decode("utf-8-sig"), newline="")):
        if row["#"].strip().isdecimal():
            recording = int(row["#"])
            if recording in registry:
                raise ValueError(f"Duplicate registry recording {recording}")
            registry[recording] = row
    selected = set(map(int, previous["recordings"]))
    source_groups = groups(registry, selected)
    declared = {}
    for recording in sorted(selected):
        if rate := re.search(r"FramesPerHour\s*=\s*(\d+(?:\.\d+)?)", registry[recording]["Other params"]):
            declared[recording] = Fraction(rate[1])
    rates = set(declared.values())
    if len(rates) != 1:
        raise ValueError("Expected a single exceptional frame rate")
    rate, = rates

    raw = loadmat(archive_mat, simplify_cells=True, variable_names=["nfkb"])["nfkb"]
    records = {int(row["id"]): row["metrics"]["time_series"] for row in raw}
    width, = {matrix.shape[1] for matrix in records.values()}
    design, right = interpolation_matrix(rate, width)
    fits = {}
    controls = []
    for recording, matrix in sorted(records.items()):
        complete = np.isfinite(matrix).all(axis=1)
        if recording in declared:
            fits[recording] = {"rows": len(matrix), "complete_rows": int(complete.sum()),
                               **consistency(matrix, design)}
        else:
            controls.append(matrix[complete])
    mismatched_rates = {}
    samples = np.concatenate([records[recording] for recording in declared])
    full_samples = samples[np.isfinite(samples).all(axis=1)]
    for alternative in (Fraction("11.50"), Fraction("11.60")):
        other, _ = interpolation_matrix(alternative, width)
        mismatched_rates[str(float(alternative))] = consistency(full_samples, other)

    export_times = [Fraction(60 * i, EXPORT_FRAMES_PER_HOUR) for i in range(width)]
    latest_source_times = [60 * i / rate for i in right]
    delays = [source - reported for source, reported in zip(latest_source_times, export_times, strict=True)]
    unresolved_at_cutoff = Counter(
        sum(source > cutoff for source in latest_source_times[:i + 1])
        for i, cutoff in enumerate(export_times)
    )
    return {
        "source": "S10",
        "registry": previous["registry"],
        "registry_sha256": previous["registry_sha256"],
        "mat_sha256": previous["mat_sha256"],
        "published_loader": (
            "https://github.com/brookstaylorjr/MACKtrack/blob/"
            "50d2ef6c6fc8e5a132d23019198ad2dcf84caa40/Utilities/nfkbmetrics.m"
        ),
        "published_image_source_groups": source_groups,
        "image_directory_and_date_partitions": compare_date_groups(source_groups, previous["recordings"]),
        "interpolation": {
            "recordings_with_declared_native_rate": list(declared),
            "native_frames_per_hour": float(rate),
            "export_frames_per_hour": EXPORT_FRAMES_PER_HOUR,
            "export_columns": width,
            "native_ordinates_required": design.shape[1],
            "scaled_reconstruction_tolerance": SCALED_TOLERANCE,
            "declared_recordings": fits,
            "other_recordings_complete_row_controls": consistency(np.concatenate(controls), design),
            "wrong_rate_complete_row_controls": mismatched_rates,
            "columns_with_support_after_export_label": sum(delay > 0 for delay in delays),
            "maximum_nominal_delay_minutes": float(max(delays)),
            "latest_native_frame_zero_based_for_each_column": right,
            "number_of_nominal_prefix_cutoffs_by_count_of_unavailable_export_columns": dict(
                sorted(unresolved_at_cutoff.items())
            ),
        },
        "scope": (
            "Image groups use exact registry paths. Field and frame selectors are requested indices. "
            "Interpolation consistency is computed on the archived processed values and the published nominal grid. "
            "A causal benchmark still needs observed image times, prefilter measurements and independent preparation IDs."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry_csv", type=Path)
    parser.add_argument("archive_mat", type=Path)
    parser.add_argument("registry_receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.registry_csv, args.archive_mat, args.registry_receipt), indent=2))


if __name__ == "__main__":
    main()
