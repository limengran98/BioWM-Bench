"""Recover S11 Figure 2 membership from published vector trajectories and source cells."""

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
import pymupdf

from scripts.audit_s11_workbook_cache import NS, REL, cells


ARTICLE = "https://doi.org/10.15252/msb.20156458"
PUBLIC_PDF = (
    "https://www.research-collection.ethz.ch/server/api/core/bitstreams/"
    "dad01ecf-b399-4844-b206-11c9e296d04d/content"
)
ARCHIVE_SHA256 = "75b49684b19ca949301cb58d451c410d34e57e7b4fd0db105e4addbd534ffedc"
PDF_SHA256 = "7884c8dedba8faf3665049c1db3e33bd02a2c51a671a6bd69fd56b9e71e6562f"
BAR_ORDER = ("EGF 1ngml,_sustain", "EGF_25ngml_sustain", "NGF 2ngml_ sustain", "NGF_50ngml_sustain")
TIMES = tuple(range(-4, 67, 2))
MINIMUM_SIMILARITY = 0.99997
MINIMUM_MARGIN = 0.01
X_TOLERANCE_POINTS = 0.035
BAR_TOLERANCE = 0.001


def read_workbook(archive):
    archive_bytes = archive.read_bytes()
    if sha256(archive_bytes).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("S11 Figure 1 source archive differs from the published snapshot")
    with ZipFile(BytesIO(archive_bytes)) as release:
        name, = (p for p in release.namelist() if p.endswith(".xlsx"))
        workbook = release.read(name)
    trajectories, membership = [], []
    with ZipFile(BytesIO(workbook)) as book:
        main = ET.fromstring(book.read("xl/workbook.xml"))
        rels = {item.attrib["Id"]: item.attrib["Target"]
                for item in ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
        shared = ["".join(t.text or "" for t in item.findall(".//s:t", NS))
                  for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        for sheet in main.findall("s:sheets/s:sheet", NS):
            target = rels[sheet.attrib[f"{{{REL}}}id"]]
            path = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            xml = ET.fromstring(book.read(path))
            entries = cells(xml.findall(".//s:c", NS), shared)
            records = [(addr[:-1], int(re.fullmatch(r"cell\s*(\d+)", value, re.I)[1]))
                       for addr, value in entries.items()
                       if re.fullmatch(r"[A-Z]+1", addr) and isinstance(value, str)
                       and re.fullmatch(r"cell\s*(\d+)", value, re.I)]
            clock = {int(value): addr[1:] for addr, value in entries.items()
                     if re.fullmatch(r"A\d+", addr) and not isinstance(value, str)}
            for col, label in records:
                trajectories.append([float(entries[col + clock[time]]) for time in TIMES])
                membership.append((sheet.attrib["name"], label))
    if len(membership) != 422 or len(set(membership)) != 422:
        raise ValueError("Unexpected S11 Figure 1 source trajectory key count")
    return membership, np.asarray(trajectories), sha256(workbook).hexdigest()


def color(rgb):
    return tuple(round(x, 4) for x in rgb)


def curve_clusters(drawings):
    grouped = defaultdict(list)
    for drawing in drawings:
        items, box = drawing["items"], drawing["rect"]
        if (drawing["type"] != "s" or not 25 <= len(items) <= 31 or drawing["width"] >= 0.6
                or not 45 < box.y0 < box.y1 < 220 or not {item[0] for item in items} <= {"l", "c"}):
            continue
        vertices = [tuple(point) for _, *points in items for point in (points[0], points[-1])]
        grouped[color(drawing["color"])].append(np.unique(vertices, axis=0))
    clusters = [(rgb, curves) for rgb, curves in grouped.items() if len(curves) > 1]
    clusters.sort(key=lambda cluster: min(vertices[:, 0].min() for vertices in cluster[1]))
    if len(clusters) != 5 or sum(len(curves) for _, curves in clusters) != 307:
        raise ValueError("Could not isolate the 307 published Figure 2A trajectories")
    return clusters


def normalized(series):
    centered = series - np.mean(series, axis=-1, keepdims=True)
    return centered / np.linalg.norm(centered, axis=-1, keepdims=True)


def match_curves(clusters, candidates):
    recovered, fitted, observed = [], [], []
    shifted = Counter({offset: 0 for offset in (-2, -1, 1, 2)})
    for cluster, (_, curves) in enumerate(clusters, 1):
        positions = np.median([curve[:, 0] for curve in curves if len(curve) == 32], axis=0)
        for curve in curves:
            distances = abs(curve[:, 0, None] - positions[None])
            assign = distances.min(axis=1) <= X_TOLERANCE_POINTS
            columns = distances.argmin(axis=1)[assign]
            y = -curve[assign, 1]
            if len(columns) < 25 or len(set(columns)) != len(columns):
                raise ValueError("A plotted trajectory lacks sufficient regular time points")
            rows = candidates[:, columns + 2]
            shape = normalized(y)
            similarities = normalized(rows) @ shape
            best, second = np.argsort(similarities)[-1:-3:-1]
            score, runner_up = float(similarities[best]), float(similarities[second])
            if score < MINIMUM_SIMILARITY or score - runner_up < MINIMUM_MARGIN:
                raise ValueError("A trajectory is not uniquely traced to the published workbook")
            for offset in shifted:
                shifted[offset] += int(np.max(normalized(candidates[:, columns + 2 + offset]) @ shape)
                                       >= MINIMUM_SIMILARITY)
            recovered.append((int(best), cluster, len(columns), score, runner_up))
            fitted.append(rows[best])
            observed.append(y)
    if len({match[0] for match in recovered}) != len(recovered) or any(shifted.values()):
        raise ValueError("Trajectory matching violates cell uniqueness or the shifted clock controls")
    x = np.concatenate(fitted)
    y = np.concatenate(observed)
    design = np.column_stack((x, np.ones(len(x))))
    affine = np.linalg.lstsq(design, y, rcond=None)[0]
    max_deviation = float(np.max(abs(design @ affine - y)))
    if affine[0] <= 0 or max_deviation > 0.08:
        raise ValueError("Matched curves do not share the plotted emission-ratio scale")
    return recovered, shifted, max_deviation


def check_bars(drawings, palette, counts):
    bars = defaultdict(dict)
    for drawing in drawings:
        box = drawing["rect"]
        if (drawing["fill"] is None or not 240 < box.x0 < box.x1 < 360
                or not 240 < box.y0 < box.y1 < 334 or drawing["type"] != "f"):
            continue
        rgb = color(drawing["fill"])
        if rgb in palette:
            bars[round(box.x0, 2)][palette[rgb]] = box.height
    if len(bars) != 4:
        raise ValueError("Expected four condition bars in Figure 2C")
    comparisons = {}
    largest = 0
    for sheet, x in zip(BAR_ORDER, sorted(bars), strict=True):
        segments = bars[x]
        if set(segments) != set(range(1, 6)):
            raise ValueError("A condition bar is missing a cluster segment")
        scale = sum(segments.values())
        cells_for_sheet = sum(counts[sheet].values())
        published = {cluster: height / scale for cluster, height in sorted(segments.items())}
        counted = {cluster: counts[sheet][cluster] / cells_for_sheet for cluster in published}
        errors = {cluster: abs(published[cluster] - counted[cluster]) for cluster in published}
        largest = max(largest, *errors.values())
        comparisons[sheet] = {
            "plotted_figure_2c_fractions": published,
            "reconstructed_figure_2a_fractions": counted,
            "segments_differing_above_tolerance": [cluster for cluster, error in errors.items()
                                                  if error > BAR_TOLERANCE],
        }
    return comparisons, largest


def audit(pdf, archive):
    pdf_bytes = pdf.read_bytes()
    if sha256(pdf_bytes).hexdigest() != PDF_SHA256:
        raise ValueError("S11 PDF differs from the audited ETH delivery")
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc[4]
        if "Quantification of ERK activity trajectory heterogeneity" not in page.get_text():
            raise ValueError("Expected Figure 2 on page five of the archive")
        drawings = page.get_drawings()
    membership, values, workbook_hash = read_workbook(archive)
    clusters = curve_clusters(drawings)
    recovered, shifted, max_deviation = match_curves(clusters, values)
    counts = defaultdict(Counter)
    labeled = defaultdict(lambda: defaultdict(list))
    for index, cluster, _, _, _ in recovered:
        sheet, cell = membership[index]
        counts[sheet][cluster] += 1
        labeled[sheet][cluster].append(cell)
    palette = {rgb: idx for idx, (rgb, _) in enumerate(clusters, 1)}
    bars, bar_error = check_bars(drawings, palette, counts)
    totals = Counter(sheet for sheet, _ in membership)
    return {
        "source": "S11",
        "article": ARTICLE,
        "public_pdf": PUBLIC_PDF,
        "pdf_sha256": PDF_SHA256,
        "figure_1_archive_sha256": ARCHIVE_SHA256,
        "figure_1_workbook_sha256": workbook_hash,
        "figure_2_page_in_eth_pdf": 5,
        "figure_2a_paths_matched": len(recovered),
        "source_table_candidates": len(membership),
        "reference_grid_minutes": [0, 62, 2],
        "plotted_grid_points_per_curve": dict(sorted(Counter(match[2] for match in recovered).items())),
        "minimum_match_cosine_similarity": min(match[3] for match in recovered),
        "maximum_runner_up_cosine_similarity": max(match[4] for match in recovered),
        "minimum_similarity_margin": min(match[3] - match[4] for match in recovered),
        "same_affine_scale_maximum_residual_points": max_deviation,
        "shifted_clock_matches_by_minutes": {2 * offset: count for offset, count in shifted.items()},
        "figure_2c_segments_compared": sum(len(bar["plotted_figure_2c_fractions"]) for bar in bars.values()),
        "figure_2c_max_absolute_fraction_difference": bar_error,
        "figure_2c_comparison_fraction_tolerance": BAR_TOLERANCE,
        "figure_2c_comparisons": bars,
        "conditions": {
            sheet: {
                "worksheet_trajectories": totals[sheet],
                "figure_2a_trajectories": sum(counts[sheet].values()),
                "worksheet_cell_numbers_by_figure_2_cluster": {
                    cluster: sorted(cell_ids) for cluster, cell_ids in sorted(labeled[sheet].items())
                },
            } for sheet in BAR_ORDER
        },
        "scope": (
            "The recovered labels identify spreadsheet cells and plotted clusters. "
            "The independent acquisition groups and original image channels needed for prefix-visible segmentation remain unavailable."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eth_pdf", type=Path)
    parser.add_argument("figure_1_source_archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.eth_pdf, args.figure_1_source_archive), indent=2))


if __name__ == "__main__":
    main()
