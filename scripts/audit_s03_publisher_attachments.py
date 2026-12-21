"""Audit the coverage of the published S03 figure attachments and movie previews."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import permutations
import json
from pathlib import Path
import struct
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.io import loadmat

BASE = "https://www.ebi.ac.uk/biostudies/files/S-EPMC10794069/"
FILES = (
    "NIHMS1954430-supplement-st1.csv", "NIHMS1954430-supplement-supp_material.docx",
    "NIHMS1954430-supplement-sv1.avi", "NIHMS1954430-supplement-sv2.avi",
)
MATRIX_SHA = "69495462c1ee0f7f10eb04963803b55a7f2852833aebcd95ca166a4e3cc415fa"
AUTHOR_SHA = "72d736c28efcdc342d6d5c3883e69944f214b97b2b86fd357c2ced890904549b"
VIDEO_ORDERS = ((2, 1, 3, 0), (1, 2, 0, 3))
DOCX_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def csv_table(data):
    values = csv.reader(StringIO(data.decode("utf-8-sig")))
    header = next(values)
    rows = list(values)
    return header, [row[0] for row in rows], np.array([row[1:] for row in rows], dtype=float)


def compare_gene_table(publisher, author):
    with ZipFile(author) as archive:
        path, = [name for name in archive.namelist() if name.endswith("/logCPM_table.csv")]
        other = archive.read(path)
    p_headers, p_ids, p_values = csv_table(publisher)
    a_headers, a_ids, a_values = csv_table(other)
    if p_headers != a_headers or p_values.shape != (11272, 12) or not np.array_equal(p_values, a_values):
        raise ValueError("Publisher and author numerical gene tables differ")
    return {
        "data_rows": len(p_ids),
        "data_values_exactly_equal_in_original_row_order": p_values.size,
        "shared_label_strings": len(set(p_ids) & set(a_ids)),
        "data_rows_with_exact_label_agreement": sum(a == b for a, b in zip(a_ids, p_ids, strict=True)),
    }


def document_contents(data):
    with ZipFile(BytesIO(data)) as archive:
        if archive.testzip() is not None:
            raise ValueError("Damaged publisher DOCX")
        names = archive.namelist()
        tree = ET.fromstring(archive.read("word/document.xml"))
    return {
        "figure_image_parts": sum(name.startswith("word/media/") for name in names),
        "embedded_parts": sum(name.startswith("word/embeddings/") for name in names),
        "tables_in_document": sum(node.tag == DOCX_NS + "tbl" for node in tree.iter()),
    }


def movie_contents(data):
    if data[:4] != b"RIFF" or data[8:12] != b"AVI " or struct.unpack_from("<I", data, 4)[0] + 8 != len(data):
        raise ValueError("Unexpected AVI container signature or size")
    header = data.index(b"avih") + 8
    micros, _, _, _, declared_frames, _, tracks, _, width, height = struct.unpack_from("<10I", data, header)
    pos = data.index(b"movi") + 4
    frames = []
    while data[pos:pos + 4] == b"00dc":
        length = struct.unpack_from("<I", data, pos + 4)[0]
        payload = data[pos + 8:pos + 8 + length]
        with Image.open(BytesIO(payload)) as jpeg:
            if jpeg.format != "JPEG" or jpeg.size != (width, height):
                raise ValueError("Unexpected encoded video frame")
            frames.append(np.asarray(jpeg.convert("RGB"))[70:289, 88:830])
        pos += 8 + length + (length & 1)
    if tracks != 1 or len(frames) != declared_frames or data[pos:pos + 4] != b"ix00":
        raise ValueError("AVI frame inventory differs from its header")

    plots = np.stack(frames)
    gray = plots[:, :, :, 1]
    fixed = np.median(gray, axis=0)
    cursor = ((fixed - gray) > 125).sum(axis=1).argmax(axis=1) + 88
    if not np.all(np.diff(cursor) > 0):
        raise ValueError("Unexpected nonmonotonic cursor in published preview")
    tail = plots[:, :, -380:].astype(np.int16)
    red = (tail[:, :, :, 0] - tail[:, :, :, 1] > 85) & (tail[:, :, :, 0] - tail[:, :, :, 2] > 85)
    overlap = (red[0] & red).sum(axis=(1, 2)) / (red[0] | red).sum(axis=(1, 2))
    return {
        "frames": len(frames), "video_streams": tracks, "frame_dimensions": [width, height],
        "microseconds_per_playback_frame": micros,
        "first_last_detected_cursor_x": [int(cursor[0]), int(cursor[-1])],
        "right_hand_plot_red_trace_pixels_in_first_frame": int(red[0].sum()),
        "right_hand_plot_red_trace_min_jaccard_with_first_frame": float(overlap.min()),
    }


def audit(source, matrix_path, author_path):
    if sha256(matrix_path.read_bytes()).hexdigest() != MATRIX_SHA:
        raise ValueError("Unexpected published S03 matrix")
    if sha256(author_path.read_bytes()).hexdigest() != AUTHOR_SHA:
        raise ValueError("Unexpected author companion archive")
    catalog = source / "publisher-biostudies.json"
    sizes = {x["path"]: x["size"] for x in json.loads(catalog.read_bytes())["section"]["files"]}
    if sizes.keys() != set(FILES):
        raise ValueError("Publisher catalogue coverage differs")
    attachments = {}
    blobs = {}
    for name in FILES:
        blob = (source / name).read_bytes()
        if len(blob) != sizes[name]:
            raise ValueError(f"{name} differs from BioStudies length")
        attachments[name] = {"bytes": len(blob), "sha256": sha256(blob).hexdigest(), "url": BASE + name}
        blobs[name] = blob
    attachments[FILES[0]].update(compare_gene_table(blobs[FILES[0]], author_path))
    attachments[FILES[1]].update(document_contents(blobs[FILES[1]]))

    matrix = loadmat(matrix_path, variable_names=["scmatcomb_norm"])["scmatcomb_norm"]
    first, second = matrix[:, :83], matrix[:, 83:166]
    meta = np.unique(matrix[:, 166:172].astype(int), axis=0)
    if len(meta) != 75 or set(matrix[:, -1]) != {1, 2, 3}:
        raise ValueError("Unexpected chamber metadata")
    groups = {}
    for label in (1, 2, 3):
        rows = meta[meta[:, -1] == label]
        orders = {tuple(r[1:5] % 4) for r in rows if len(set(r[1:5])) == 4}
        if len(rows) != 25 or orders != set(permutations(range(4))):
            raise ValueError("Archive does not cover the expected complete condition design")
        groups[str(label)] = {
            "chamber_condition_ids": len(rows), "complete_four_item_permutations": len(orders),
            "control_ids": [int(r[0]) for r in rows if len(set(r[1:5])) != 4],
            "published_cells": int(np.count_nonzero(matrix[:, -1] == label)),
        }
    for name, order in zip(FILES[2:], VIDEO_ORDERS, strict=True):
        chamber, = [int(r[0]) for r in meta if r[-1] == 2 and tuple(r[1:5] % 4) == order]
        attachments[name].update(movie_contents(blobs[name]), chamber_condition_supported_by_caption=chamber)

    nan = np.isnan(matrix).any(axis=1)
    return {
        "source": "S03",
        "publication": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10794069/",
        "publisher_catalog_sha256": sha256(catalog.read_bytes()).hexdigest(),
        "matrix_sha256": MATRIX_SHA, "author_package_sha256": AUTHOR_SHA,
        "attachments": attachments,
        "matrix_design_groups": groups,
        "numeric_observation_frames": first.shape[1],
        "biological_replicates_reported_in_figure_1_heatmap_per_condition": 2,
        "raw_matrix_rows": matrix.shape[0],
        "trace_rows_removed_by_author_full_row_nan_mask": int(nan.sum()),
        "removed_trace_rows_with_finite_first_eight_trace_values": int((nan & np.isfinite(first[:, :8]).all(axis=1)).sum()),
        "retained_trace_rows_with_infinities_in_second_block": int((~nan & np.isinf(second).any(axis=1)).sum()),
        "decision": (
            "The two AVI previews identify experimental conditions and retain late trace "
            "pixels in their initial frames. The study reports two independent replicates "
            "for the Figure 1 heatmaps. Its three released design groups describe complete "
            "condition sets and supply no cell-to-acquisition mapping. Formal splits "
            "still require acquisition identifiers and measurements before retrospective filtering."
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("publisher_directory", type=Path)
    p.add_argument("matrix", type=Path)
    p.add_argument("author_package", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.publisher_directory, args.matrix, args.author_package),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
