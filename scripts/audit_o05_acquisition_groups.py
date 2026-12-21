"""Check acquisition evidence for the recovered O05 Figure 4 pair membership."""

import argparse
import csv
import gzip
import io
import json
import subprocess
from collections import defaultdict
from hashlib import sha256
from pathlib import Path


AUTHOR_COMMIT = "6633d4d468f56031ea197474e09921088d878512"
MATRIX_SHA256 = "0e8a07d36a4b06bc8ced881bf97114adc2b55681b5ccf00d29e4f80e05107b22"
MEMBERSHIP_SHA256 = "94f411f3da9b9abdccb7d80b73e6effeb2b98c932d1558471cacb946e51fae8b"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def metadata(repo, name):
    content = git(repo, "show", f"{AUTHOR_COMMIT}:data/{name}")
    return sha256(content).hexdigest(), list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))


def count_columns(path, samples):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if len(header) != 1013 or len(set(header)) != len(header):
            raise ValueError("Unexpected O05 count-matrix sample axis")
        columns = {sample: header.index(sample) for sample in samples}
        fingerprints = {sample: sha256() for sample in samples}
        genes = set()
        for row in reader:
            if row[0] in genes or len(row) != len(header):
                raise ValueError("O05 count matrix contains a duplicate gene or a short row")
            genes.add(row[0])
            for sample, column in columns.items():
                fingerprints[sample].update(f"{row[column]}\n".encode("ascii"))
    if len({value.digest() for value in fingerprints.values()}) != len(samples):
        raise ValueError("A Figure 4 count column duplicates another listed sample")
    return len(genes), len(columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("author_repo", type=Path)
    parser.add_argument("figure_membership", type=Path)
    parser.add_argument("published_count_matrix", type=Path)
    args = parser.parse_args()

    published = args.figure_membership.read_bytes()
    count_hash = sha256(args.published_count_matrix.read_bytes()).hexdigest()
    if sha256(published).hexdigest() != MEMBERSHIP_SHA256 or count_hash != MATRIX_SHA256:
        raise ValueError("Figure membership or published count matrix does not match the fixed input")
    figure_pairs = json.loads(published)["pairs"]
    # Collect historical tree paths, including files later removed from the main branch.
    history = git(args.author_repo, "rev-list", AUTHOR_COMMIT).splitlines()
    paths = sorted(set(git(args.author_repo, "log", "--format=", "--name-only",
                          AUTHOR_COMMIT).decode().splitlines()) - {""})
    meta_hash, rows = metadata(args.author_repo, "meta.final.csv")
    aux_hash, auxiliary = metadata(args.author_repo, "InfoContent_Updated_VX-ASPC-9_4.csv")
    if meta_hash != json.loads(published)["author_metadata_sha256"]:
        raise ValueError("Historical metadata and the membership audit used different metadata")
    records = {row["sample_ID"]: row for row in rows}
    companion = {row["original_sample_name"]: row for row in auxiliary}
    n_genes, n_columns = count_columns(args.published_count_matrix, [
        sample for pair in figure_pairs for sample in pair["sample_ids_before_after"]
    ])
    dates = defaultdict(list)
    design_batches = defaultdict(list)
    sequencing_runs = defaultdict(list)
    rows_by_pair = defaultdict(list)
    for row in rows:
        if row["sampling_type"] == "Live_seq" and row["double_extraction"]:
            rows_by_pair[row["Cell_type"], row["Batch"], row["double_extraction"]].append(row)

    pair_table = []
    for pair in figure_pairs:
        before, after = (records[sample] for sample in pair["sample_ids_before_after"])
        cell_type, batch, label = (before[key] for key in ("Cell_type", "Batch", "double_extraction"))
        if (cell_type, batch, label) != tuple(after[key] for key in ("Cell_type", "Batch", "double_extraction")):
            raise ValueError(f"Different batch, cell type or pair label for {label}")
        if before["Date"] != after["Date"] or before["Sequencing_run"] != after["Sequencing_run"]:
            raise ValueError(f"Expected the same date and sequencing run for {label}")
        design_batches[cell_type, batch].append(label)
        sequencing_runs[before["Sequencing_run"]].append(label)
        if before["Date"]:
            dates[before["Date"]].append(label)
        extraction_ids = [companion[row["original_sample_name"]]["Extract_NO"] or None for row in (before, after)]
        if cell_type == "ASPC" and extraction_ids != label.split("_"):
            raise ValueError(f"Auxiliary extraction identifiers differ for {label}")
        pair_table.append({
            "pair_label": label, "cell_type": cell_type, "geo_accessions": pair["geo_accessions_before_after"],
            "technical_batch": batch, "sequencing_run": before["Sequencing_run"],
            "metadata_date": before["Date"] or None, "auxiliary_extraction_ids": extraction_ids,
            "independent_acquisition_id": None,
        })

    all_aspc_candidates = {label for (cell_type, _, label), members in rows_by_pair.items()
                           if cell_type == "ASPC" and len(members) == 2
                           and {row["double_extraction_order"] for row in members} == {"1", "2"}}
    listed_aspc = {p["pair_label"] for p in pair_table if p["cell_type"] == "ASPC"}
    report = {
        "source_id": "O05", "task": "A3", "status": "pair_membership_fixed_acquisition_split_pending",
        "fixed_inputs": {"figure_membership_sha256": MEMBERSHIP_SHA256, "count_matrix_sha256": count_hash,
                         "author_metadata_sha256": meta_hash, "auxiliary_metadata_sha256": aux_hash},
        "author_history": {"commit": AUTHOR_COMMIT, "reachable_commits": len(history),
                           "tracked_paths": len(paths), "tracked_data_paths": [p for p in paths if p.startswith("data/")]},
        "count_matrix_genes": n_genes, "distinct_published_pair_columns": n_columns,
        "technical_batches_by_design": {f"{cell_type}/{batch}": labels
                                        for (cell_type, batch), labels in design_batches.items()},
        "sequencing_runs": sequencing_runs, "pairs_with_reported_date": dates,
        "ordered_aspc_candidates_absent_from_figure": sorted(all_aspc_candidates - listed_aspc),
        "validated_acquisition_ids": 0, "formal_fold_assignment": None, "pairs": pair_table,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
