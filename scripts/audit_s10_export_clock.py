"""Recover S10's numerical export grid and compare public processing revisions."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import loadmat

ARCHIVE_SHA256 = "403ff5cd78102d0d8b2b837f47c26930d6a48b3e4c71188a63b08fbe694a874d"
HOURS_PER_STEP = 1 / 12
ATOL = 1e-11
HISTORY_URL = "https://github.com/brookstaylorjr/MACKtrack/commits/master/Utilities/nfkbmetrics.m"


def trapezoids(signal):
    return (signal[:, 1:] + signal[:, :-1]) * (HOURS_PER_STEP / 2)


def compare(expected, published):
    expected_finite = np.isfinite(expected)
    published_finite = np.isfinite(published)
    valid = expected_finite & published_finite
    bad = np.count_nonzero(expected_finite != published_finite)
    bad += np.count_nonzero(valid & ~np.isclose(expected, published, atol=ATOL, rtol=1e-12))
    return int(bad), int(valid.sum())


def recover_boundaries(increments, one_hour_values):
    boundaries, counts = [], Counter()
    for hour, published in enumerate(one_hour_values.T):
        start, stop = hour * 12, (hour + 1) * 12
        expected = [
            (compare(increments[:, lo:hi - 1].sum(axis=1), published), lo, hi)
            for lo in range(max(0, start - 2), start + 3)
            for hi in range(stop - 2, stop + 3)
        ]
        candidates = [(lo, hi, finite) for (bad, finite), lo, hi in expected if not bad]
        if len(candidates) != 1:
            raise ValueError(f"Non-unique integration boundaries at hour {hour + 1}")
        lo, hi, finite = candidates[0]
        if boundaries and lo != boundaries[-1][1]:
            raise ValueError(f"Non-contiguous integration boundaries at hour {hour + 1}")
        boundaries.append((lo, hi))
        counts["one_hour_values_reproduced"] += finite
    counts["one_hour_windows"] = len(boundaries)
    return boundaries, counts


def audit_record(metrics, aux):
    signal = metrics["time_series"]
    increments = trapezoids(signal)
    saved_increments = np.diff(metrics["integrals"], axis=1)
    valid = np.isfinite(saved_increments) & np.isfinite(increments)
    residuals = abs(saved_increments[valid] - increments[valid])
    if np.any(residuals > ATOL):
        raise ValueError("An archive integral differs from the fixed five-minute step")
    windows = sliding_window_view(signal, 3, axis=1)
    smoothed = np.median(windows, axis=-1)
    derivative = (smoothed[:, 2:] - smoothed[:, :-2]) * 6
    ref = metrics["derivatives"][:, 1:-1]
    valid_derivative = np.isfinite(derivative) & np.isfinite(ref)
    if np.any(abs(derivative[valid_derivative] - ref[valid_derivative]) > ATOL):
        raise ValueError("The archived derivative differs from the interior median-filtered derivative")

    boundaries, counts = recover_boundaries(increments, metrics["intwin1"])
    counts.update(fixed_step_integral_increments=int(residuals.size),
                  median_derivatives_reproduced=int(valid_derivative.sum()))
    for hour, published in enumerate(metrics["intwin3"].T):
        lo, hi = boundaries[hour][0], boundaries[hour + 2][1]
        bad, finite = compare(increments[:, lo:hi - 1].sum(axis=1), published)
        if bad:
            raise ValueError(f"One-hour boundaries fail to reproduce the three-hour summary at {hour + 1}")
        counts.update(three_hour_windows=1, three_hour_values_reproduced=finite)

    elapsed = np.rint(metrics["off_times"] * 12).astype(int)
    freq = aux["freq"]
    fft_size = 2 * (len(freq) - 1)
    if not np.allclose(freq, np.fft.rfftfreq(fft_size, d=300), atol=1e-16, rtol=1e-12):
        raise ValueError("Unexpected archived frequency grid")
    depth = int(elapsed.max())
    for i in np.flatnonzero(elapsed > 0):
        counts["spectra_compared"] += 1
        for pad in (6, 12):
            keep = min(depth, elapsed[i] + 1 + pad) - 1
            trace = signal[i, :keep]
            trace = trace[np.isfinite(trace)]
            if trace.size:
                estimate = np.abs(np.fft.rfft(trace - trace.mean(), n=fft_size) / trace.size)
                matches = np.allclose(estimate, aux["fft"][i], atol=ATOL, rtol=1e-10)
                counts[f"spectra_matching_pad_{pad}"] += int(matches)
    return {
        "rows": signal.shape[0],
        "columns": signal.shape[1],
        "one_hour_windows_with_shifted_boundaries": {
            str(hour + 1): {"start_column_1based": lo + 1, "end_column_1based": hi}
            for hour, (lo, hi) in enumerate(boundaries) if (lo, hi) != (hour * 12, (hour + 1) * 12)
        },
        "largest_step_integral_error": float(residuals.max()),
        "totals": dict(counts),
    }


def inspect_history(history, directory, threshold_grid):
    revisions = []
    for row in json.loads(history.read_text(encoding="utf-8")):
        commit = row["sha"]
        data = (directory / f"{commit}.m").read_bytes()
        source = data.decode()
        parameters = (
            re.search(r"addParameter\(p,\s*'Baseline',\s*(\d+(?:\.\d+)?)", source),
            re.search(r"addParameter\(p,\s*'TrimFrame',\s*(\d+)", source),
            re.search(r"aux\.thresholds\s*=\s*linspace\(0,\s*baseline\*3,\s*(\d+)", source),
            re.search(r"\boff_pad\s*=\s*(\d+)", source),
        )
        compatible = False
        if all(parameters):
            threshold_base, trim, bins, padding = [x[1] for x in parameters]
            compatible = (int(trim) == 255 and int(bins) == len(threshold_grid) and int(padding) == 12
                          and "smoothed = medfilt1(metrics.time_series,3,[],2);" in source
                          and np.allclose(threshold_grid, np.linspace(0, float(threshold_base) * 3, int(bins)),
                                          atol=ATOL, rtol=0))
        revisions.append({
            "commit": commit,
            "committed_utc": row["commit"]["committer"]["date"],
            "sha256": sha256(data).hexdigest(),
            "archive_signatures_compatible_with_defaults": bool(compatible),
        })
    return revisions


def audit(archive, history, directory):
    if sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected published S10 archive")
    recordings = loadmat(archive, variable_names=["nfkb"], simplify_cells=True)["nfkb"]
    protocols = {}
    total = Counter()
    grid = recordings[0]["aux"]["thresholds"]
    for record in recordings:
        if not np.array_equal(record["aux"]["thresholds"], grid):
            raise ValueError("The S10 archive mixes threshold grids")
        number = str(record["id"])
        result = audit_record(record["metrics"], record["aux"])
        protocols[number] = result
        total.update(result["totals"])
    return {
        "source": "S10",
        "published_archive_sha256": ARCHIVE_SHA256,
        "tracker_history_url": HISTORY_URL,
        "numeric_grid_minutes": 5,
        "recordings": protocols,
        "totals": dict(total),
        "history": inspect_history(history, directory, grid),
        "decision": (
            "Five minutes is the numerical export step. In 310 and 311, archived hour "
            "summaries use boundaries offset from nominal column blocks. The derived fields "
            "match two public default algorithm signatures. These signatures and the "
            "numerical grid do not identify a specific export revision, camera frame "
            "timestamps, acquisition batches or preprocessing visible at each forecast cutoff."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("revisions", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive, args.history, args.revisions), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
