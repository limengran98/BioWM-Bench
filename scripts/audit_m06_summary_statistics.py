"""Verify the M06 published field moments and confidence interval columns."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from zipfile import ZipFile


DATA_DIGEST = "8044009c9ab5e96c6bdd9331931595610fe4f213dfeede438a7b359e0ae4c364"
R_DIGEST = "88b6c950e0dd1f6cfca7289116975eefe88f798099cec8238fd7c63b8eddf1eb"
PANELS = {
    "6.Supplement.1a": ("fig6-figsupp1", "Coloc"),
    "6.Supplement.1b": ("fig6-figsupp1", "Coloc"),
    "6c": ("fig6", "Coloc"),
    "6d": ("fig6", "Area"),
    "7b": ("fig7", "Fold.Change"),
    "7c": ("fig7", "Fold.Change"),
}
KEY = ("Experiment", "Condition", "Frame")
TOLERANCE = 1e-6


def number(value):
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def pooled_moments(fields):
    included = [(n, mean, sd) for n, mean, sd in fields if n > 0]
    if any(mean is None or (n > 1 and sd is None) for n, mean, sd in included):
        return None
    count = sum(n for n, _, _ in included)
    if count == 0:
        return 0, None, None
    mean = math.fsum(n * value for n, value, _ in included) / count
    squared_deviations = math.fsum(
        n * (value - mean) ** 2 + ((n - 1) * sd ** 2 if n > 1 else 0)
        for n, value, sd in included
    )
    sd = math.sqrt(squared_deviations / (count - 1)) if count > 1 else None
    return count, mean, sd


def compare_intervals(rows, fields):
    expected_bounds, published_bounds = [], []
    rejected_tokens = Counter()
    measurements = Counter()
    for row in rows:
        n, mean, sd = (number(row[field]) for field in fields)
        low, high = number(row["CI.LOW"]), number(row["CI.HIGH"])
        expected = None
        if n is not None and n > 0 and mean is not None and sd is not None and sd >= 0:
            width = 1.96 * sd / math.sqrt(n)
            expected = (mean - width, mean + width)
        expected_bounds.append(expected)
        published_bounds.append((low, high) if low is not None and high is not None else None)
        if low is None or high is None:
            measurements["rows_with_nonfinite_bounds"] += 1
            rejected_tokens.update(
                row[name] for name, value in (("CI.LOW", low), ("CI.HIGH", high)) if value is None
            )
        if expected is None:
            measurements["rows_with_unavailable_formula"] += 1
        if mean is not None and low is not None and high is not None and (mean < low or mean > high):
            measurements["rows_with_mean_outside_interval"] += 1

    def matches(observed, expected):
        return all(abs(a - b) <= TOLERANCE for a, b in zip(observed, expected))

    for observed, expected in zip(published_bounds, expected_bounds):
        if observed is None or expected is None:
            continue
        measurements["comparable_rows"] += 1
        if matches(observed, expected):
            measurements["matching_formula"] += 1
        else:
            measurements["mismatching_formula"] += 1
            if any(other is not None and matches(observed, other) for other in expected_bounds):
                measurements["mismatches_matching_another_rows_formula"] += 1

    names = (
        "comparable_rows", "matching_formula", "mismatching_formula",
        "rows_with_nonfinite_bounds", "rows_with_unavailable_formula",
        "rows_with_mean_outside_interval", "mismatches_matching_another_rows_formula",
    )
    return {**{name: measurements[name] for name in names}, "nonfinite_bound_tokens": dict(rejected_tokens)}


def panel_statistics(panel, metric, data):
    field_rows, summary_rows = (
        list(csv.DictReader(StringIO(contents.decode("utf-8-sig")), delimiter="\t"))
        for contents in data
    )
    columns = ("N.Cells", f"Mean.{metric}", f"SD.{metric}")
    groups = defaultdict(list)
    field_keys = set()
    split_counts = 0
    for row in field_rows:
        key = tuple(row[c] for c in KEY)
        field_key = (*key, row["Position"])
        if field_key in field_keys:
            raise ValueError(f"Duplicate field and frame in {panel}")
        field_keys.add(field_key)
        n = int(row[columns[0]])
        if n < 0:
            raise ValueError(f"Negative cell count in {panel}")
        split_counts += int(n == int(row["N.Cells.Mothers"]) + int(row["N.Cells.Daughters"]))
        groups[key].append((n, number(row[columns[1]]), number(row[columns[2]])))

    results = {
        "field_rows": len(field_rows),
        "summary_rows": len(summary_rows),
        "field_rows_with_matching_mother_and_daughter_count_sum": split_counts,
        "summary_rows_with_matching_key": 0,
        "summary_rows_with_matching_pooled_count_mean_and_sample_sd": 0,
        "summary_rows_with_unavailable_pooled_moments": 0,
    }
    summary_keys = set()
    for row in summary_rows:
        key = tuple(row[column] for column in KEY)
        if key in summary_keys:
            raise ValueError(f"Duplicate summary key in {panel}")
        summary_keys.add(key)
        if key not in groups:
            continue
        results["summary_rows_with_matching_key"] += 1
        pooled = pooled_moments(groups[key])
        recorded = tuple(number(row[column]) for column in columns)
        if pooled is None or any(value is None for value in (*pooled, *recorded)):
            results["summary_rows_with_unavailable_pooled_moments"] += 1
        elif pooled[0] == recorded[0] and all(
            abs(a - b) <= TOLERANCE for a, b in zip(pooled[1:], recorded[1:])
        ):
            results["summary_rows_with_matching_pooled_count_mean_and_sample_sd"] += 1

    if {"CI.LOW", "CI.HIGH"} <= summary_rows[0].keys():
        results["intervals"] = compare_intervals(summary_rows, columns)
    return results


def audit(data_archive, analysis_script, publisher_directory):
    if sha256(data_archive.read_bytes()).hexdigest() != DATA_DIGEST:
        raise ValueError("Data archive differs from the audited Zenodo release")
    if sha256(analysis_script.read_bytes()).hexdigest() != R_DIGEST:
        raise ValueError("Analysis script differs from the audited Zenodo release")
    panels = {}
    with ZipFile(data_archive) as archive:
        for panel, (publisher_panel, metric) in PANELS.items():
            field_name = f"Data.Figure.{panel}.txt"
            names = (field_name, f"Summary.{field_name}")
            data = [archive.read(f"Data/{name}") for name in names]
            publisher_name = f"elife-88750-{publisher_panel}-data1-v1.zip"
            with ZipFile(publisher_directory / publisher_name) as publisher:
                if data != [publisher.read(name) for name in names]:
                    raise ValueError(f"Publisher and Zenodo members differ in {panel}")
            panels[panel] = {
                "publisher_archive": publisher_name,
                "identical_table_sha256": {
                    name: sha256(contents).hexdigest() for name, contents in zip(names, data)
                },
                **panel_statistics(panel, metric, data),
            }
    return {
        "source": "M06",
        "zenodo_release": "https://zenodo.org/records/10471016",
        "paper": "https://doi.org/10.7554/eLife.88750.3",
        "data_archive_sha256": DATA_DIGEST,
        "analysis_script_sha256": R_DIGEST,
        "analysis_script_cell_count_and_interval_lines": [[4813, 4827], [5785, 5796]],
        "grouping_key": list(KEY),
        "absolute_tolerance": TOLERANCE,
        "interval_formula_in_table_units": "mean ± 1.96 * sample_sd / sqrt(N.Cells)",
        "panels": panels,
        "benchmark_gate": "Per-cell trajectories or distributions, recording times and independent grouping remain necessary.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_archive", type=Path)
    parser.add_argument("analysis_script", type=Path)
    parser.add_argument("publisher_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.data_archive, args.analysis_script, args.publisher_directory), indent=2))


if __name__ == "__main__":
    main()
