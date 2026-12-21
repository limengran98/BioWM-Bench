"""Audit visibility of reconstructed track length on published M04 centroids."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from biowm.m04_benchmark import archive_files, read_columns
from biowm.prefix_forecast import HISTORY, HORIZON
from scripts.audit_m04_detection_geometry import CELL, GROUP_KEYS, SAMPLES, source_provenance

TRACKER = "de97f904911464b051512e831c3f5a48b0ce4b09"
RADIUS, GAP = 20, 5
ORIGINS = (8, 16, 32, 48)


def adjacent_links(left, right):
    if not len(left) or not len(right):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    distance = cdist(left, right, "sqeuclidean")
    allowed = distance <= RADIUS**2
    penalty = (min(distance.shape) + 1) * RADIUS**2
    start, end = linear_sum_assignment(np.where(allowed, distance, penalty))
    keep = allowed[start, end]
    return start[keep], end[keep]


def gap_links(left, right):
    if not len(left) or not len(right):
        return [], []
    distance = cdist(left, right, "sqeuclidean")
    start, end = np.where(distance <= RADIUS**2)
    ordering = np.argsort(distance[start, end], kind="stable")
    seen_starts, seen_ends = set(), set()
    accepted_starts, accepted_ends = [], []
    for a, b in zip(start[ordering], end[ordering]):
        if a not in seen_starts and b not in seen_ends:
            seen_starts.add(a)
            seen_ends.add(b)
            accepted_starts.append(a)
            accepted_ends.append(b)
    return accepted_starts, accepted_ends


def infer_edges(frames):
    offsets = np.cumsum([0] + [len(points) for points in frames])
    successor = np.full(offsets[-1], -1, dtype=int)
    predecessor = successor.copy()
    for i, (left, right) in enumerate(zip(frames, frames[1:])):
        start, end = adjacent_links(left, right)
        successor[offsets[i] + start] = offsets[i + 1] + end
        predecessor[offsets[i + 1] + end] = offsets[i] + start
    for i, source in enumerate(frames[:-2]):
        source_nodes = np.arange(offsets[i], offsets[i + 1])
        for j in range(i + 2, min(i + GAP + 1, len(frames))):
            target_nodes = np.arange(offsets[j], offsets[j + 1])
            left = np.flatnonzero(successor[source_nodes] < 0)
            right = np.flatnonzero(predecessor[target_nodes] < 0)
            start, end = gap_links(source[left], frames[j][right])
            parent = source_nodes[left[start]]
            child = target_nodes[right[end]]
            successor[parent] = child
            predecessor[child] = parent
    return offsets, successor, predecessor


def ages(predecessor, successor):
    observed = np.ones(len(predecessor), dtype=int)
    extra = np.zeros_like(observed)
    for child, parent in enumerate(predecessor):
        if parent >= 0:
            observed[child] = observed[parent] + 1
    for parent in reversed(range(len(successor))):
        child = successor[parent]
        if child >= 0:
            extra[parent] = extra[child] + 1
    return observed, extra


def audit_field(frames, origins=ORIGINS):
    offsets, successor, predecessor = infer_edges(frames)
    observed, extra = ages(predecessor, successor)
    counts = Counter(detections=int(offsets[-1]), fields=1, reconstructed_tracks=int((predecessor < 0).sum()))
    for origin in origins:
        if origin + HORIZON > len(frames):
            continue
        lo, hi = offsets[origin - 1:origin + 1]
        _, _, prefix_predecessor = infer_edges(frames[:origin])
        counts["prefix_runs"] += 1
        counts["visible_predecessor_differences"] += int((predecessor[:hi] != prefix_predecessor).sum())
        counts["visible_origin_detections"] += int(hi - lo)
        known = observed[lo:hi]
        complete = known + extra[lo:hi]
        history_eligible = known >= HISTORY
        counts["origin_detections_with_eight_visible_track_records"] += int(history_eligible.sum())
        counts["origin_detections_full_track_at_least_twelve"] += int((complete >= HISTORY + HORIZON).sum())
        counts["origin_detections_visible_track_at_least_twelve"] += int((known >= HISTORY + HORIZON).sum())
        counts["origin_detections_with_eight_visible_history_full_track_at_least_twelve"] += int(
            (history_eligible & (complete >= HISTORY + HORIZON)).sum()
        )
    return counts


def validate_control():
    frames = [np.array([[0.0, 0.0]]) for _ in range(16)]
    result = audit_field(frames, (8,))
    assert result["visible_predecessor_differences"] == 0
    assert result["origin_detections_with_eight_visible_track_records"] == 1
    assert result["origin_detections_full_track_at_least_twelve"] == 1
    assert result["origin_detections_visible_track_at_least_twelve"] == 0
    offsets, after, before = infer_edges([frames[0], np.empty((0, 2)), frames[2]])
    assert offsets.tolist() == [0, 1, 1, 2] and after.tolist() == [1, -1] and before.tolist() == [-1, 0]


def audit(manifest, wheel, source):
    validate_control()
    archive = source / f"simpletracker-{TRACKER}.zip"
    protocol = source / "protocol-europepmc.xml"
    original_sources = source_provenance(source / "cell-finder-2b406d1.zip",
                                         source / "light_sweep_experiments-v1.zip")
    protocol_data = protocol.read_bytes()
    protocol_hash = sha256(protocol_data).hexdigest()
    tracker_hash = sha256(archive.read_bytes()).hexdigest()
    if protocol_hash != "523b42e2b5b273bd599783a6f7c5a6c4732289bb94abb957811b2edd3f8da402":
        raise ValueError("Unexpected M04 protocol XML")
    if tracker_hash != "3764c63079b55f1a35521f8ddc78e40192c9720cc8373f6c178155fe92124ad3":
        raise ValueError("Unexpected public tracker snapshot")
    published = ET.fromstring(protocol_data)
    availability = next(section for section in published.findall(".//sec")
                        if section.findtext("title") == "Data and code availability")
    words = " ".join("".join(availability.itertext()).split())
    assert "time-lapse microscopy images" in words and "To request access" in words
    assert len(published.findall(".//supplementary-material")) == 0
    files = {path.name: (path, receipt) for path, receipt in archive_files(manifest)}
    samples = {}
    total = Counter()
    for sample in SAMPLES:
        path, receipt = files[sample]
        raw = path.read_bytes()
        if len(raw) != receipt["bytes"] or sha256(raw).hexdigest() != receipt["sha256"]:
            raise ValueError(f"{sample} differs from the frozen manifest")
        table = read_columns(raw, wheel, (*GROUP_KEYS, "frame", *CELL))
        stats = Counter()
        for _, group in table.groupby(list(GROUP_KEYS), observed=True, sort=True):
            points = {int(frame): rows[list(CELL)].to_numpy(dtype=float)
                      for frame, rows in group.groupby("frame", sort=True)}
            frame_stack = [points.get(i, np.empty((0, 2))) for i in range(1, max(points) + 1)]
            assert all(np.isfinite(frame).all() for frame in frame_stack)
            stats.update(audit_field(frame_stack))
        samples[sample] = {"sha256": receipt["sha256"], "counts": dict(stats)}
        total.update(stats)
    assert total["detections"] == 600642 and total["fields"] == 96 and total["prefix_runs"] == 384
    return {
        "source": "M04",
        "protocol_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11284393/",
        "protocol_xml_sha256": protocol_hash,
        "protocol_xml_source": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11284393/fullTextXML",
        "author_source_provenance": original_sources,
        "protocol_supplementary_material_elements": 0,
        "tracker_url": f"https://github.com/tinevez/simpletracker/tree/{TRACKER}",
        "tracker_archive_sha256": tracker_hash,
        "max_link_distance_pixels": RADIUS,
        "max_gap_frames_between_detections": GAP,
        "prefix_frame_numbers": ORIGINS,
        "samples": samples,
        "total": dict(total),
        "scope": (
            "Candidate tracks were reconstructed from published centroids with squared-distance "
            "linear assignment between adjacent frames and greedy gap closing. The Hungarian port "
            "may select another optimum for ties. Only the recovered code's structure, not author "
            "track identities, is compared. Track record counts can include gaps."
        ),
        "decision": (
            "Using full-movie track lifespan to choose which cells enter a prefix evaluation "
            "uses information from after the observation cutoff. Independent cross-frame cell "
            "identity or the original image stacks remain required for formal "
            "evaluation of source M04."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Frozen M04 acquisition manifest")
    parser.add_argument("wheel", type=Path, help="Published prfmodel wheel used by the M04 reader")
    parser.add_argument("source", type=Path, help="Directory containing the pinned code archives and protocol XML")
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest, args.wheel, args.source), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
