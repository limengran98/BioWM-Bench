"""Find reused S11 source trajectories and audit their published time coordinates."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial import cKDTree

from scripts.audit_s11_workbook_cache import NS, REL, cells


ARCHIVES = {
    1: (8, "75b49684b19ca949301cb58d451c410d34e57e7b4fd0db105e4addbd534ffedc"),
    3: (9, "15902caeb69e2fbc7914f51fa9b96eef6bc2194e31cc74461b4a1621e465bf9a"),
    4: (10, "10c1e8232bb64c86ffe0bf5658e37b6d6887505b2dac0c3cb52677e2276803da"),
}
ANCHOR = 16
ANCHOR_TOLERANCE = 1e-5
SIGNAL_TOLERANCE = 1e-7


def workbook_tracks(archive):
    with ZipFile(BytesIO(archive)) as release:
        member, = (name for name in release.namelist() if name.endswith(".xlsx"))
        raw = release.read(member)
    with ZipFile(BytesIO(raw)) as book:
        main = ET.fromstring(book.read("xl/workbook.xml"))
        shared = ["".join(t.text or "" for t in item.findall(".//s:t", NS))
                  for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        rels = {item.attrib["Id"]: item.attrib["Target"]
                for item in ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
        for sheet in main.findall("s:sheets/s:sheet", NS):
            target = rels[sheet.attrib[f"{{{REL}}}id"]]
            path = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            entries = cells(ET.fromstring(book.read(path)).findall(".//s:c", NS), shared)
            columns = [(addr[:-1], int(re.fullmatch(r"cell\s*(\d+)", value, re.I)[1]))
                       for addr, value in entries.items()
                       if re.fullmatch(r"[A-Z]+1", addr) and isinstance(value, str)
                       and re.fullmatch(r"cell\s*(\d+)", value, re.I)]
            clock = sorted((int(value), addr[1:]) for addr, value in entries.items()
                           if re.fullmatch(r"A\d+", addr) and not isinstance(value, str))
            if not columns or not clock or not np.all(np.diff([minute for minute, _ in clock]) == 2):
                raise ValueError(f"Unexpected trajectory grid in {sheet.attrib['name']}")
            for col, label in columns:
                series = np.asarray([float(entries[col + address]) for _, address in clock])
                yield sheet.attrib["name"], label, clock[0][0], series


def shifted_matches(series):
    shapes, owners, starts = [], [], []
    for i, y in enumerate(series):
        windows = sliding_window_view(y, ANCHOR)
        centered = windows - windows.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        valid = np.flatnonzero(np.isfinite(norms) & (norms > 1e-8))
        shapes.append(centered[valid] / norms[valid, None])
        owners.extend([i] * len(valid))
        starts.extend(valid)
    tree = cKDTree(np.concatenate(shapes))
    hits = tree.query_pairs(ANCHOR_TOLERANCE, p=np.inf, output_type="ndarray")
    owners, starts = np.asarray(owners), np.asarray(starts)
    fragments = defaultdict(set)
    for left, right in hits:
        a, b = int(owners[left]), int(owners[right])
        if a == b:
            continue
        if a > b:
            a, b, left, right = b, a, right, left
        offset = int(starts[right] - starts[left])
        fragments[a, b, offset].add(int(starts[left]))

    matched = []
    for (a, b, offset), starts in sorted(fragments.items()):
        starts = np.asarray(sorted(starts))
        runs = np.split(starts, np.flatnonzero(np.diff(starts) != 1) + 1)
        run = max(runs, key=len)
        lo, hi = int(run[0]), int(run[-1]) + ANCHOR
        left, right = series[a][lo:hi], series[b][lo + offset:hi + offset]
        if np.array_equal(left, right):
            matched.append((a, b, lo, hi, offset, "exact"))
            continue
        x, y = left - left.mean(), right - right.mean()
        slope = (x @ y) / (x @ x)
        if slope > 0 and np.max(abs(slope * x - y)) <= SIGNAL_TOLERANCE:
            matched.append((a, b, lo, hi, offset, "positive_affine"))
    return matched, len(owners)


def audit(directory):
    keys, clocks, values = [], [], []
    source_archives = {}
    for fig, (suffix, expected) in ARCHIVES.items():
        name = f"44320_2015_BFMSB156458_MOESM{suffix}_ESM.zip"
        data = (directory / name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Source data differs from the audited release: {name}")
        source_archives[fig] = {"file": name, "sha256": expected}
        for sheet, cell, first_minute, values_for_cell in workbook_tracks(data):
            keys.append((fig, sheet, cell))
            clocks.append(first_minute)
            values.append(values_for_cell)
    if len(keys) != 1532 or len(set(keys)) != len(keys):
        raise ValueError("Expected 1,532 distinct Figure, worksheet and local cell keys")

    matches, anchors = shifted_matches(values)
    groups = {}
    offsets = Counter()
    reused = set()
    identical_labels = 0
    for a, b, lo, hi, offset, kind in matches:
        group_a, group_b = keys[a][:-1], keys[b][:-1]
        cell_a, cell_b = keys[a][-1], keys[b][-1]
        time_a = clocks[a] + 2 * lo
        time_b = clocks[b] + 2 * (lo + offset)
        time_difference = time_b - time_a
        values_in_common = hi - lo
        key = (group_a, group_b, kind, time_a, time_b, time_difference, values_in_common)
        groups.setdefault(key, []).append([cell_a, cell_b])
        offsets[time_difference] += 1
        reused.update((a, b))
        if keys[a][0] != keys[b][0]:
            identical_labels += cell_a == cell_b
    if len(reused) != 2 * len(matches):
        raise ValueError("A cell appears in multiple reuse edges and needs component-aware grouping")
    return {
        "source": "S11",
        "article": "https://doi.org/10.15252/msb.20156458",
        "source_archives": source_archives,
        "source_trajectories": len(keys),
        "anchor_frames": ANCHOR,
        "searched_nonconstant_anchors": anchors,
        "anchor_tolerance": ANCHOR_TOLERANCE,
        "affine_signal_tolerance": SIGNAL_TOLERANCE,
        "reuse_pairs": dict(Counter(pair[-1] for pair in matches)),
        "cross_figure_pairs_with_unchanged_local_cell_numbers": identical_labels,
        "clock_offsets_in_minutes_right_minus_left": dict(sorted(offsets.items())),
        "reuse_groups": [
            {"left_figure": left[0], "left_sheet": left[1], "right_figure": right[0], "right_sheet": right[1],
             "signal_relation": kind, "left_first_matched_minute": first_a, "right_first_matched_minute": first_b,
             "clock_offset_minutes": offset, "identical_or_affine_frames": frames,
             "local_cell_number_pairs": sorted(pairs)}
            for (left, right, kind, first_a, first_b, offset, frames), pairs in sorted(groups.items())
        ],
        "trajectory_entries_after_merging_confirmed_pairs": len(keys) - len(matches),
        "scope": (
            "Each recorded pair must stay together in a holdout split. The offsets are differences between "
            "spreadsheet clocks, and acquisition identity and the original image timestamps remain unresolved."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the three S11 source ZIPs")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2))


if __name__ == "__main__":
    main()
