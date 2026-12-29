"""Cross-check sparse O04 GEO count matrices against their original metadata."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import warnings

import numpy as np
import rdata
from scipy.sparse import csc_matrix

ACCESSIONS = {
    "GSM7670613": "timecourse-glia",
    "GSM7670614": "pulse-glia",
}
FIGURE_SAMPLE = {"GSM7670613": ("Timecourse", "1", 4), "GSM7670614": ("Pulse", "2", 5)}
TIMECOURSE_EXTRA_HASHES = ("P7:B7:PLATE2", "TC7:A7:PLATE2")


def read_csv(archive, stem, suffix):
    with archive.extractfile(f"{stem}_{suffix}.csv.gz") as member, gzip.open(member, "rt") as stream:
        return list(csv.DictReader(stream))


def read_sparse(archive, stem):
    with archive.extractfile(f"{stem}_unfiltered_raw_counts.RDS.gz") as member:
        stream = io.BytesIO(gzip.decompress(member.read()))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message='Missing constructor for R class "dgCMatrix"')
        raw = rdata.read_rds(stream)
    if set(vars(raw)) != {"i", "p", "Dim", "Dimnames", "x", "factors", "class"}:
        raise ValueError(f"{stem} counts are not the expected sparse R matrix")
    shape = tuple(int(n) for n in raw.Dim)
    values = raw.x
    if (not np.isfinite(values).all() or (values < 0).any() or (values > np.iinfo(np.int32).max).any()
            or not np.equal(values, values.astype(np.int32)).all()):
        raise ValueError(f"{stem} contains invalid UMI counts")
    matrix = csc_matrix((values.astype(np.int32), raw.i, raw.p), shape=shape)
    matrix.check_format(full_check=True)
    if not matrix.has_canonical_format:
        raise ValueError(f"{stem} contains unsorted or duplicate sparse coordinates")
    return matrix, raw.Dimnames


def by_id(rows, field):
    indexed = {row[field]: row for row in rows}
    if len(indexed) != len(rows) or "" in indexed:
        raise ValueError(f"Missing or duplicate identifier in {field}")
    return indexed


def hash_qc(row, cutoff):
    ratio = row["top_to_second_best_ratio"]
    return ratio not in {"", "NA"} and float(ratio) > cutoff and float(row["n.umi"]) > 500


def compare_figure_cells(cells, accession, curated):
    cohort, suffix, cutoff = FIGURE_SAMPLE[accession]
    by_hash = {}
    for row in curated.values():
        if row["experiment"] != cohort:
            continue
        cell, _, sample = row["cell"].rpartition("_")
        if sample != suffix or cell not in cells:
            raise ValueError(f"{accession} does not contain the annotated cell {row['cell']}")
        raw = cells[cell]
        label = row["top_oligo"]
        if raw["top_oligo"] != label or float(raw["n.umi"]) != float(row["n.umi"]):
            raise ValueError(f"{accession} hash or UMI mismatch for {cell}")
        by_hash.setdefault(label, set()).add(cell)
    if not by_hash:
        raise ValueError(f"{accession} has no mapped author-annotated cells")
    eligible = {label: set() for label in by_hash}
    for cell, row in cells.items():
        label = row["top_oligo"]
        if label in eligible and hash_qc(row, cutoff):
            eligible[label].add(cell)
    if by_hash != eligible:
        raise ValueError(f"{accession} annotated cells do not equal the raw QC set for each author well")
    extra = {}
    if cohort == "Timecourse":
        for label in TIMECOURSE_EXTRA_HASHES:
            if label in by_hash:
                raise ValueError(f"{label} unexpectedly appears in the Figure 1 cohort")
            extra[label] = sum(row["top_oligo"] == label and hash_qc(row, cutoff) for row in cells.values())
    return {"cohort": cohort, "hash_ratio_strict_cutoff": cutoff,
            "figure_cells_recovered_by_hash": {label: len(ids) for label, ids in sorted(by_hash.items())},
            "figure_cells_recovered": sum(map(len, by_hash.values())),
            "qc_cells_in_extra_labeled_wells": extra}


def sample_summary(archive, accession, stem, curated):
    cells = by_id(read_csv(archive, stem, "unfiltered_cell_metadata"), "cell")
    genes = by_id(read_csv(archive, stem, "unfiltered_gene_metadata"), "id")
    hash_rows = by_id(read_csv(archive, stem, "corrected_hash_table"), "Cell")
    matrix, (features, samples) = read_sparse(archive, stem)
    if list(features) != list(genes) or list(samples) != list(cells) or matrix.shape != (len(genes), len(cells)):
        raise ValueError(f"{stem} matrix coordinates do not exactly match the annotation axes")
    umis = np.asarray(matrix.sum(axis=0)).ravel()
    released_umis = np.array([float(row["n.umi"]) for row in cells.values()])
    if not np.isfinite(released_umis).all():
        raise ValueError(f"{stem} contains invalid published UMI totals")
    with_hash = set(cells).intersection(hash_rows)
    joined = sum(cells[k]["top_oligo"] == hash_rows[k]["top_oligo"] for k in with_hash)
    all_wells, conservative = Counter(), Counter()
    for row in cells.values():
        label = row["top_oligo"]
        all_wells[label] += 1
        if hash_qc(row, 5):
            conservative[label] += 1
    summary = {
        "matrix_shape_genes_by_cells": list(matrix.shape), "umi_entries": matrix.nnz,
        "source_umi_totals_matched_exactly": int((umis == released_umis).sum()),
        "source_umi_totals_max_absolute_difference": float(np.max(np.abs(umis - released_umis))),
        "gene_and_cell_ids_match_metadata_in_order": True,
        "corrected_hash_rows": len(hash_rows), "matched_corrected_hash_rows": len(with_hash),
        "top_oligo_values_matching_corrected_hash": joined, "top_oligo_cells": dict(sorted(all_wells.items())),
        "screening_cells_by_top_oligo": dict(sorted(conservative.items())),
    }
    if curated is not None:
        summary["figure_cohort_reconciliation"] = compare_figure_cells(cells, accession, curated)
    return summary


def run(manifest, figure_cells=None):
    publication = json.loads(manifest.read_text())
    if publication["source_id"] != "O04" or publication["acquisition_status"] != "acquired":
        raise ValueError("Use the verified O04 GEO full archive")
    entry, = publication["files"]
    path = Path(entry["path"])
    with path.open("rb") as source:
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    if path.stat().st_size != entry["bytes"] or sha != entry["sha256"]:
        raise ValueError("O04 archive differs from its checksum receipt")
    curated = None
    if figure_cells is not None:
        with figure_cells.open(newline="", encoding="utf-8") as stream:
            curated = by_id(list(csv.DictReader(stream, delimiter="\t")), "cell")
        if {row["experiment"] for row in curated.values()} != {x[0] for x in FIGURE_SAMPLE.values()}:
            raise ValueError("expected both author-annotated Figure 1 cohorts")
    cohorts = {}
    with tarfile.open(path) as archive:
        for accession, label in ACCESSIONS.items():
            cohorts[accession] = sample_summary(archive, accession, f"{accession}_{label}", curated)
            print(accession, cohorts[accession]["matrix_shape_genes_by_cells"], flush=True)
    return {
        "source_id": "O04", "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "archive_sha256": sha, "rdata_version": rdata.__version__, "cohorts": cohorts,
        "screening_rule": "Count rows with n.umi > 500 and top_to_second_best_ratio > 5 for audit only.",
        "scope": "Unfiltered GEO matrices and corrected hashes. The Figure 1 cell reconciliation uses the optional author index.",
        "author_doi": "https://doi.org/10.7554/eLife.92091.3",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--figure-cells", type=Path, help="cell index emitted by audit_o04_cohorts.R")
    args = parser.parse_args()
    result = run(args.manifest, args.figure_cells)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
