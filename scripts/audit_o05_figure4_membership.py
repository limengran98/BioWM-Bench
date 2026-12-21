"""Reconcile Live-seq Fig. 4d and Extended Data Fig. 8a with release metadata.

Uses PyMuPDF, NumPy, SciPy and Pillow. Run with the archived version-of-record
PDF, author ZIP and GEO family SOFT gzip in the same source directory.
"""

import argparse
import csv
import gzip
import io
import json
from collections import Counter
from hashlib import sha256
from itertools import combinations, groupby, product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pymupdf
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


STATE_COLORS = {
    (0.502, 0.800, 0.753): "Raw264.7_not_treated",
    (0.000, 0.518, 0.443): "Raw264.7_LPS_treated",
    (0.545, 0.502, 0.294): "ASPC_not_treated",
    (0.871, 0.757, 0.486): "ASPC_DMIR_treated",
    (0.459, 0.702, 0.882): "IBA_not_treated",
}
TECHNIQUE_COLORS = {(0.094, 0.529, 0.788): "Live_seq", (0.800, 0.388, 0.157): "scRNA"}
SOURCES = {
    "article_pdf": ("live-seq-version-of-record-epfl.pdf",
                    "cfaa5c013874dfc435158b77f557bbc07fcf9673d265c8e33b31fb6750e0e94a"),
    "author_zip": ("Live-seq-1.0.0.zip",
                   "c7c4c18f3a157b9e74443f3b091d1f9cee538e00589f672bf9ae7b90fdeab8b7"),
    "geo_soft": ("GSE141064_family.soft.gz",
                 "1a693a9f950bf6f99c859361a8da461f75b5f628b22790df7cf10242f6665c83"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def marker_paths(drawings, x_min, x_max, y_min, y_max):
    markers = []
    for index, path in enumerate(drawings):
        bounds = path["rect"]
        x, y = (bounds.tl + bounds.br) * 0.5
        if (path["fill"] is not None and x_min < x < x_max and y_min < y < y_max
                and 0.5 < bounds.width < 2.5 and len(path["items"]) == 4
                and all(item[0] == "c" for item in path["items"])):
            markers.append((index, (x, y), tuple(round(value, 3) for value in path["fill"])))
    return markers


def cross_panel_assignment(reference, other):
    scale = np.ptp(other, axis=0) / np.ptp(reference, axis=0)
    offset = other.min(axis=0) - reference.min(axis=0) * scale
    for _ in range(3):
        distance = cdist(reference * scale + offset, other)
        _, order = linear_sum_assignment(distance)
        scale, offset = np.array([np.polyfit(reference[:, axis], other[order, axis], 1)
                                  for axis in range(2)]).T
    distance = cdist(reference * scale + offset, other)
    indices, order = linear_sum_assignment(distance)
    max_error = float(distance[indices, order].max())
    require(max_error < 0.007, "Figure 2 registration exceeds 0.007 PDF points")
    return order, max_error


def tick_centers(mask):
    groups = groupby(enumerate(np.flatnonzero(mask)), key=lambda item: item[1] - item[0])
    return np.array([np.mean([index for _, index in group]) for _, group in groups])


def axis_ticks(dark, row, column):
    left = 166 + 550 * column
    top = 60 + 475 * row
    vertical = dark[top:top + 430, left - 15:left + 15].sum(axis=0)
    x_axis = int(left - 15 + np.median(np.flatnonzero(vertical > vertical.max() * 0.8)) + 0.5)
    horizontal = dark[top:top + 430, x_axis + 5:x_axis + 375].sum(axis=1)
    y_axis = int(top + np.median(np.flatnonzero(horizontal > horizontal.max() * 0.8)) + 0.5)
    x_ticks = x_axis + tick_centers(dark[y_axis + 4:y_axis + 10, x_axis:x_axis + 370].sum(axis=0) > 3)
    y_ticks = y_axis - 350 + tick_centers(dark[y_axis - 350:y_axis, x_axis - 10:x_axis - 4].sum(axis=1) > 3)
    require(len(x_ticks) == len(y_ticks) == 5, "Expected five ticks on each inset axis")
    return x_axis, y_axis, x_ticks, y_ticks


def red_centers(pixels, red_green_threshold):
    red = ((pixels[:, :, 0] > 110) & (pixels[:, :, 0] - pixels[:, :, 1] > red_green_threshold)
           & (pixels[:, :, 0] - pixels[:, :, 2] > 65))
    labels, _ = ndimage.label(red)
    areas = np.bincount(labels.ravel())
    candidates = np.flatnonzero((areas > 200) & (areas < 400))
    require(len(candidates) == 24, "Expected 24 red sample markers")
    return np.array(ndimage.center_of_mass(red, labels, candidates))[:, ::-1]


def metadata_orders(rows, states, techniques):
    recognized = set(STATE_COLORS.values())
    live = [row for row in rows if row["sampling_type"] == "Live_seq"]
    whole = [row for row in rows if row["sampling_type"] == "scRNA" and row["celltype_treatment"] in recognized]
    live_states = [state for state, technique in zip(states, techniques, strict=True) if technique == "Live_seq"]
    whole_states = [state for state, technique in zip(states, techniques, strict=True) if technique == "scRNA"]
    require(techniques == ["Live_seq"] * 294 + ["scRNA"] * 554, "Unexpected Figure 4d technique order")
    require(whole_states == [row["celltype_treatment"] for row in whole], "Whole-cell metadata order differs")
    missing = Counter(row["celltype_treatment"] for row in live) - Counter(live_states)
    require(missing == {"Raw264.7_not_treated": 2}, "Unexpected difference in Live-seq membership")
    raw = [index for index, row in enumerate(live) if row["celltype_treatment"] == "Raw264.7_not_treated"]
    orders = []
    for removed in combinations(raw, 2):
        retained = [row for index, row in enumerate(live) if index not in removed]
        if live_states == [row["celltype_treatment"] for row in retained]:
            orders.append(([live[index]["sample_ID"] for index in removed], retained))
    require(len(orders) == 2, "Unexpected number of order-preserving Live-seq mappings")
    return whole, orders


def geo_accessions(path):
    accessions = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("^SAMPLE = "):
                accession = line.strip().split(" = ", 1)[1]
            if line.startswith("!Sample_title = "):
                sample = line.strip().rsplit(".", 1)[1]
                require(sample not in accessions, f"Duplicate GEO title for {sample}")
                accessions[sample] = accession
    return accessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    args = parser.parse_args()
    paths = {key: args.source_dir / name for key, (name, _) in SOURCES.items()}
    hashes = {key: sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    for key, (_, expected) in SOURCES.items():
        require(hashes[key] == expected, f"Unexpected {key} hash")
    with ZipFile(paths["author_zip"]) as archive:
        member, = (name for name in archive.namelist() if name.endswith("/meta.final.csv"))
        metadata = archive.read(member)
    rows = list(csv.DictReader(io.StringIO(metadata.decode("utf-8-sig"))))
    accessions = geo_accessions(paths["geo_soft"])
    require(len(rows) == len(accessions) == 1012 and {row["sample_ID"] for row in rows} == set(accessions),
            "Author metadata and GEO family titles do not join one-to-one")

    with pymupdf.open(paths["article_pdf"]) as pdf:
        drawings = pdf[4].get_drawings()
        figure4 = marker_paths(drawings, 60, 157, 295, 407)
        figure2 = pdf[2].get_drawings()
        figure2f = marker_paths(figure2, 370, 470, 57, 134)
        figure2g = marker_paths(figure2, 470, 560, 57, 134)
        image_ref, = pdf[25].get_images()
        raw_image = pdf.extract_image(image_ref[0])["image"]
        with Image.open(io.BytesIO(raw_image)) as image:
            pixels = np.array(image.crop((0, 0, 1645, 2000)), dtype=np.int16)

    require(len(figure4) == len(figure2f) == len(figure2g) == 848, "Unexpected embedding marker counts")
    locations = np.array([point for _, point, _ in figure4])
    state_order, state_error = cross_panel_assignment(locations, np.array([point for _, point, _ in figure2f]))
    technique_order, technique_error = cross_panel_assignment(locations, np.array([point for _, point, _ in figure2g]))
    states = [STATE_COLORS[color] for _, _, color in figure4]
    techniques = [TECHNIQUE_COLORS[figure2g[index][2]] for index in technique_order]
    require(len({(state, figure2f[index][2]) for state, index in zip(states, state_order, strict=True)}) == 5,
            "Figure 2f and Figure 4d state colors do not correspond uniquely")
    whole, orders = metadata_orders(rows, states, techniques)

    dark = pixels.max(axis=2) < 80
    main_x = np.array([item[1].x for item in drawings[854]["items"]])
    main_y = np.array([item[1].y for item in drawings[852]["items"]][::-1])
    repetitions = []
    for threshold in (75, 85, 95):
        marked = red_centers(pixels, threshold)
        pairs = []
        for index in range(12):
            row, column = divmod(index, 3)
            x_axis, y_axis, x_ticks, y_ticks = axis_ticks(dark, row, column)
            within = ((x_axis < marked[:, 0]) & (marked[:, 0] < x_axis + 376)
                      & (y_axis - 340 < marked[:, 1]) & (marked[:, 1] < y_axis))
            require(within.sum() == 2, f"Expected two red markers in inset {index + 1}")
            scale, offset = np.array([np.polyfit(x_ticks, main_x, 1), np.polyfit(y_ticks, main_y, 1)]).T
            projected = marked[within] * scale + offset
            distances = cdist(projected, locations)
            matching = []
            live_rows = orders[0][1]
            nearby = [np.flatnonzero(row[:len(live_rows)] < 0.35) for row in distances]
            for left, right in product(*nearby):
                first, second = live_rows[left], live_rows[right]
                if first["double_extraction"] and first["double_extraction"] == second["double_extraction"]:
                    matching.append((left, right))
            require(len(matching) == 1, f"Expected one metadata-consistent match for inset {index + 1}")
            nearest = np.array(matching[0])
            error = distances[np.arange(2), nearest]
            distances[np.arange(2), nearest] = np.inf
            closest_other = distances.min(axis=1)
            by_state = np.array([0, 1] if states[nearest[0]].endswith("_not_treated") else [1, 0])
            ordered = nearest[by_state]
            require(states[ordered[0]].endswith("_not_treated") and states[ordered[1]].endswith("_treated")
                    and not states[ordered[1]].endswith("_not_treated"), f"Unexpected states in inset {index + 1}")
            pairs.append((ordered, error[by_state], closest_other[by_state]))
        repetitions.append(pairs)
    baseline = repetitions[1]
    require(all(np.array_equal(candidate[0], primary[0])
                for run in repetitions for candidate, primary in zip(run, baseline, strict=True)),
            "Red marker assignments depend on the color threshold")

    pairs = []
    for index, (nearest, error, runner_up) in enumerate(baseline, 1):
        samples = [orders[0][1][point] for point in nearest]
        require(all(mapping[point]["sample_ID"] == sample["sample_ID"]
                    for _, mapping in orders for point, sample in zip(nearest, samples, strict=True)),
                "A paired sample ID depends on the order-preserving mapping")
        before, after = samples
        label = before["double_extraction"]
        require(label and label == after["double_extraction"] and before["Cell_type"] == after["Cell_type"],
                "Figure pairing and metadata pair label differ")
        pairs.append({
            "inset_in_reading_order": index, "cell_type": before["Cell_type"], "pair_label": label,
            "sample_ids_before_after": [sample["sample_ID"] for sample in samples],
            "geo_accessions_before_after": [accessions[sample["sample_ID"]] for sample in samples],
            "metadata_order_before_after": [sample["double_extraction_order"] for sample in samples],
            "metadata_batch_before_after": [sample["Batch"] for sample in samples],
            "metadata_date_before_after": [sample["Date"] or None for sample in samples],
            "distance_pdf_points": np.round(error, 6).tolist(),
            "closest_other_distance_pdf_points": np.round(runner_up, 6).tolist(),
        })
    require(len({sample for pair in pairs for sample in pair["sample_ids_before_after"]}) == 24,
            "Expected 24 distinct paired samples")
    require(Counter(pair["cell_type"] for pair in pairs) == {"ASPC": 8, "Raw264.7_G9": 4},
            "Pair counts differ from the article")
    report = {
        "source_id": "O05", "task": "A3", "status": "published_figure_membership_recovered",
        "source_hashes": hashes, "author_metadata_sha256": sha256(metadata).hexdigest(),
        "figure2_f_and_g_max_registration_error_pdf_points": [round(state_error, 6), round(technique_error, 6)],
        "figure4_marker_counts": {"Live_seq": 294, "scRNA": len(whole)},
        "live_order_compatible_omissions": [removed for removed, _ in orders],
        "red_green_thresholds_with_identical_membership": [75, 85, 95],
        "pairs": pairs,
        "scope": "The order-preserving background, inset geometry and pair labels jointly recover the plotted pairs. Independent acquisition membership remains unverified.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
