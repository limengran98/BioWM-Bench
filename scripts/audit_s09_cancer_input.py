"""Audit one validated S09 MATLAB input before retrospective track filtering."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import h5py
import numpy as np

from biowm.bergen_benchmark import write_json
from biowm.s09_benchmark import FRAMES, MINIMUM_PREFIX_FRAMES, FORECAST_ORIGINS, coverage_counts, coverage_rows
from scripts.audit_s09_prefix import hash_file


ABSOLUTE_RATIO_THRESHOLD = 10.0


def audit(path, receipt, replicate):
    expected_member = f"cancerdata/d{replicate}.mat"
    if receipt["member"] != expected_member or path.stat().st_size != receipt["bytes"]:
        raise ValueError("The MATLAB input does not match the requested replicate receipt")
    if hash_file(path) != receipt["sha256"]:
        raise ValueError("The MATLAB input differs from its verified SHA-256")

    totals = Counter()
    endpoint_coverage = Counter(wells_with_coordinate_arrays=0, prefix_tracks_with_coordinate_arrays=0,
                                prefix_tracks_without_coordinates=0,
                                prefix_tracks_without_coordinates_with_final_erk_frame=0)
    coverage = np.zeros((len(FORECAST_ORIGINS), 3), dtype=np.int64)
    observation_count = tail_count = 0
    total = square_total = tail_total = tail_square_total = 0.0
    wells, empty = [], []
    with h5py.File(path, "r") as archive:
        slots = archive[f"d{replicate}"]
        if slots.shape not in ((1, 96), (96, 1)) or slots.attrs.get("MATLAB_class") != b"cell":
            raise ValueError("Expected a MATLAB cell array of 96 well slots")
        for well, ref in enumerate(slots[()].flat, 1):
            if not ref or not isinstance(archive[ref], h5py.Group):
                empty.append(well)
                continue
            data = archive[ref]["data"]
            values = data["ekar"]
            if values.ndim != 2 or values.shape[0] < FRAMES:
                raise ValueError(f"Well {well} lacks the published ERK time grid")
            tracks = values.shape[1]
            x, y = data.get("x"), data.get("y")
            coordinate_arrays = (isinstance(x, h5py.Dataset) and isinstance(y, h5py.Dataset)
                                 and x.shape == y.shape == (11, tracks))
            endpoint_coverage["wells_with_coordinate_arrays"] += int(coordinate_arrays)
            counts = Counter(tracks=tracks, contiguous_151_frame_prefix=0, complete_190_frames=0,
                             eligible_prefix_missing_final_frame=0)
            for first in range(0, tracks, 1024):
                columns = slice(first, first + 1024)
                block = values[:FRAMES, columns]
                finite = np.isfinite(block)
                observed = block[finite].astype(np.float64, copy=False)
                tail = observed[np.abs(observed) > ABSOLUTE_RATIO_THRESHOLD]
                observation_count += observed.size
                tail_count += tail.size
                total += float(observed.sum())
                square_total += float(np.square(observed).sum())
                tail_total += float(tail.sum())
                tail_square_total += float(np.square(tail).sum())
                prefix = finite[:MINIMUM_PREFIX_FRAMES].all(axis=0)
                counts["contiguous_151_frame_prefix"] += int(prefix.sum())
                counts["complete_190_frames"] += int(finite.all(axis=0).sum())
                counts["eligible_prefix_missing_final_frame"] += int((prefix & ~finite[-1]).sum())
                coverage += coverage_counts(finite, prefix)
                if coordinate_arrays:
                    has_coordinates = (np.isfinite(x[:, columns]) & np.isfinite(y[:, columns])).any(axis=0)
                    missing = prefix & ~has_coordinates
                    endpoint_coverage["prefix_tracks_with_coordinate_arrays"] += int(prefix.sum())
                    endpoint_coverage["prefix_tracks_without_coordinates"] += int(missing.sum())
                    endpoint_coverage["prefix_tracks_without_coordinates_with_final_erk_frame"] += int(
                        (missing & finite[-1]).sum())
            wells.append({"well": well, **counts})
            totals.update(counts)
    if not wells or not observation_count:
        raise ValueError("The replicate contained no wells with observed ERK values")
    center = total / observation_count
    centered_squares = max(0.0, square_total - total * center)
    tail_centered_squares = tail_square_total - 2 * center * tail_total + tail_count * center**2
    ratio_scale = {"absolute_tail_threshold": ABSOLUTE_RATIO_THRESHOLD, "finite_observations": observation_count,
                   "absolute_tail_observations": tail_count,
                   "population_standard_deviation": float(np.sqrt(centered_squares / observation_count)),
                   "absolute_tail_fraction_of_centered_squares": (tail_centered_squares / centered_squares
                                                                 if centered_squares else None)}
    return {"source_id": "S09", "member": expected_member, "member_sha256": receipt["sha256"],
            "audited_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "replicate": replicate,
            "frames": FRAMES, "present_wells": len(wells), "empty_wells": empty, "counts": dict(totals),
            "forecast_coverage": coverage_rows(coverage), "endpoint_coordinate_coverage": dict(endpoint_coverage),
            "erk_ratio_scale": ratio_scale,
            "grouping": "replicate and MATLAB well slot", "wells": wells,
            "status": "Individual replicate audited before formal leave-one-replicate-out scoring."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicate", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.input, json.loads(args.receipt.read_text(encoding="utf-8")), args.replicate)
    write_json(args.output, result)
    print(f"S09 replicate {args.replicate}: {result['present_wells']} wells, {result['counts']}", flush=True)


if __name__ == "__main__":
    main()
