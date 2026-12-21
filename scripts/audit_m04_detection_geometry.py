"""Audit published M04 detection coordinates and first-frame QC provenance."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

from biowm.m04_benchmark import FEATURES, MIN_POPULATION, archive_files, case_metadata, read_columns
from biowm.o02_benchmark import file_sha256
from biowm.prefix_forecast import HISTORY, HORIZON


CELL_FINDER = "2b406d1c7bf65bf03ace055503748e6383ea8dac"
CELL_FINDER_SHA256 = "1f6f3f9c1dba3220f9489aaf9a53adf3337c61a04573c503257f248aff29eaf7"
LIGHT_SWEEP_SHA256 = "6a580e944af8f764e948483bab28426432fcaf8ce5ccf1af9ab89c19ec677c7e"
SAMPLES = ("20210721_1_yMM1607_pMM0846_pMM0847.mat", "20210810_1_yMM1604_pMM0845_pMM1079.mat",
           "20210827_2_yMM1624_pMM0845_pMM1079.mat")
GROUP_KEYS = ("experiment", "well", "position")
CELL = ("cCellX", "cCellY")
NUCLEUS = ("cNucX", "cNucY")
RADII = (5, 10, 20)


def source_file(archive, digest, name):
    if file_sha256(archive) != digest:
        raise ValueError(f"{archive.name} differs from the audited release")
    with ZipFile(archive) as release:
        member, = (path for path in release.namelist() if path.endswith("/" + name))
        return release.read(member).decode().splitlines()


def source_provenance(cell_finder, light_sweep):
    find = source_file(cell_finder, CELL_FINDER_SHA256, "find_cells.m")
    track = source_file(cell_finder, CELL_FINDER_SHA256, "track_cells.m")
    detect = source_file(light_sweep, LIGHT_SWEEP_SHA256, "calc_1_run_cellfinder_in_folder_light_sweep.m")
    collect = source_file(light_sweep, LIGHT_SWEEP_SHA256, "calc_2_collect_measurements_light_sweep.m")
    if ("cell_ROIs.ID(:,1) = randperm(size(cell_ROIs,1))" not in find[267]
            or "simpletracker(feature_position" not in track[45] or "track_data_temp.track_ID" not in track[60]
            or "find_cells(images" not in detect[162] or "measure_cells(images" not in detect[165]
            or any("track_cells(" in line.split("%", 1)[0] for line in detect)
            or "isoutlier(detrend(x,2)" not in collect[145] or "drop_frame" not in collect[147]):
        raise ValueError("The frozen author code does not support the recorded identity and QC provenance")
    return {
        "cell_finder_commit": CELL_FINDER,
        "cell_finder_archive_sha256": CELL_FINDER_SHA256,
        "light_sweep_archive_sha256": LIGHT_SWEEP_SHA256,
        "detection_id": "find_cells.m assigns a random permutation across individual detections at line 268.",
        "coordinate_tracking": "track_cells.m assigns a separate track_ID. The published image-export entry calls detection and measurement, then exports without that tracking call.",
        "frame_qc": "The published aggregation script marks drop_frame using well-level counts after a quadratic detrend over the recorded sequence.",
    }


def unambiguous_edges(left, right, radius):
    distances = cKDTree(left).sparse_distance_matrix(cKDTree(right), radius, output_type="coo_matrix")
    left_degree = np.bincount(distances.row, minlength=len(left))
    right_degree = np.bincount(distances.col, minlength=len(right))
    unique = (left_degree[distances.row] == 1) & (right_degree[distances.col] == 1)
    return (distances.row[unique], distances.col[unique],
            int((left_degree > 1).sum()), int((right_degree > 1).sum()))


def geometry(table):
    total = {radius: Counter() for radius in RADII}
    adjacent = 0
    for _, group in table.groupby(list(GROUP_KEYS), observed=True, sort=True):
        previous_frame, previous = None, None
        lengths = {}
        for frame, rows in group.groupby("frame", sort=True):
            points = rows[list(CELL)].to_numpy(dtype=float)
            points = points[np.isfinite(points).all(axis=1)]
            neighboring = previous_frame is not None and frame == previous_frame + 1
            if neighboring and len(previous) and len(points):
                adjacent += 1
            for radius, counts in total.items():
                next_lengths = np.ones(len(points), dtype=np.int64)
                if neighboring and len(previous) and len(points):
                    start, stop, left_ambiguous, right_ambiguous = unambiguous_edges(previous, points, radius)
                    next_lengths[stop] = lengths[radius][start] + 1
                    counts.update(opportunities=len(previous), ambiguous_previous=left_ambiguous,
                                  ambiguous_next=right_ambiguous, unique_links=len(start))
                counts["chains_reaching_benchmark_window"] += int((next_lengths == HISTORY + HORIZON).sum())
                counts["candidate_windows_ending_this_frame"] += int((next_lengths >= HISTORY + HORIZON).sum())
                counts["longest_chain_frames"] = max(counts["longest_chain_frames"], int(next_lengths.max(initial=0)))
                lengths[radius] = next_lengths
            previous_frame, previous = frame, points
    return adjacent, {str(radius): dict(counts) for radius, counts in total.items()}


def audit_samples(manifest, wheel):
    available = {path.name: (path, row) for path, row in archive_files(manifest)}
    for sample in SAMPLES:
        path, receipt = available[sample]
        raw = path.read_bytes()
        if len(raw) != receipt["bytes"] or sha256(raw).hexdigest() != receipt["sha256"]:
            raise ValueError(f"{sample} differs from its acquisition receipt")
        table = read_columns(raw, wheel, (*GROUP_KEYS, "ID", "frame", *CELL, *NUCLEUS))
        if table.duplicated([*GROUP_KEYS, "ID"]).any():
            raise ValueError(f"{sample} contains repeated detection IDs in a field")
        centers = table[list(CELL)].to_numpy(dtype=float)
        nuclei = table[list(NUCLEUS)].to_numpy(dtype=float)
        finite = np.isfinite(centers).all(axis=1)
        combined = finite & np.isfinite(nuclei).all(axis=1)
        adjacent, links = geometry(table)
        yield {"file": sample, "file_sha256": receipt["sha256"], "detections": len(table),
               "fields": len(table[list(GROUP_KEYS)].drop_duplicates()), "finite_cell_centers": int(finite.sum()),
               "both_centers_finite": int(combined.sum()),
               "both_centers_identical": int((centers[combined] == nuclei[combined]).all(axis=1).sum()),
               "nonempty_adjacent_field_frame_pairs": adjacent, "radii_pixels": links}


def case_counts(data, partition):
    return {fold: sum(1 for _ in case_metadata(data, int(fold), partition)) for fold in data["folds"]}


def audit_qc(run_spec, manifest, clock_audit):
    data = json.loads(run_spec.read_bytes())
    if data["archives"] != {path.name: rec["sha256"] for path, rec in archive_files(manifest)}:
        raise ValueError("M04 A2 archive membership differs from the release manifest")
    origin = str(data["training_frames"][0])
    audited_wells = data["wells"]
    flagged = {well: value["frames"][origin] for well, value in audited_wells.items()
               if origin in value["frames"] and value["frames"][origin]["qc_excluded"]}
    clock = json.loads(clock_audit.read_bytes())
    records = {row["file"]: row for row in clock["files"]}
    if (clock["source_id"] != "M04" or records.keys() != data["archives"].keys()
            or sum(row["rows"] for row in records.values()) != data["full_release_rows"]
            or clock["duplicate_fields_across_files"] or clock["failed"]):
        raise ValueError("M04 clock audit differs from the A2 release")
    missing = {"/".join(map(str, field)): sum(row["nonfinite_by_reporter"][name] for name in FEATURES)
               for row in records.values() for field in row["fields"]}
    lower, upper = deepcopy(data), deepcopy(data)
    for well, metadata in audited_wells.items():
        for frame, counts in metadata["frames"].items():
            if counts["qc_excluded"]:
                # Missing-value counts from an entire MAT file bound the finite rows of each frame.
                lower["wells"][well]["frames"][frame]["valid"] = max(counts["valid"], counts["rows"] - missing[well])
                upper["wells"][well]["frames"][frame]["valid"] = counts["rows"]
    return {"a2_spec_sha256": file_sha256(run_spec), "frozen_wells": len(audited_wells),
            "clock_audit_sha256": file_sha256(clock_audit),
            "first_frame": int(origin), "minimum_population": MIN_POPULATION,
            "first_frame_flagged_wells": flagged,
            "first_frame_flags_could_change_well_eligibility": [well for well, frame in flagged.items()
                                                               if frame["valid"] < MIN_POPULATION <= frame["rows"]],
            "frozen_query_counts": case_counts(data, "test"), "frozen_training_case_counts": case_counts(data, "train"),
            "query_count_bounds_without_flags": {"lower": case_counts(lower, "test"), "upper": case_counts(upper, "test")},
            "training_case_count_bounds_without_flags": {"lower": case_counts(lower, "train"), "upper": case_counts(upper, "train")},
            "other_flagged_frames_by_frame_number": dict(sorted(Counter(
                int(frame) for well in audited_wells.values() for frame, rec in well["frames"].items()
                if frame != origin and rec["qc_excluded"]).items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("a2_spec", type=Path)
    parser.add_argument("clock_audit", type=Path)
    parser.add_argument("cell_finder", type=Path)
    parser.add_argument("light_sweep", type=Path)
    args = parser.parse_args()
    result = {"source": "M04", "provenance": source_provenance(args.cell_finder, args.light_sweep),
              "a2_qc": audit_qc(args.a2_spec, args.manifest, args.clock_audit),
              "samples": list(audit_samples(args.manifest, args.wheel)),
              "benchmark_window_frames": HISTORY + HORIZON,
              "scope": "Geometry uses adjacent frames without gap filling or intensity. Identity still needs independent evidence. A2 QC bounds case eligibility under flag removal. The audit does not refit methods or rescore targets."}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
