"""Freeze O07 genetic endpoint folds and independent support/query measurement pools."""

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from .bergen_benchmark import write_json
from .o02_benchmark import write_array


PREFIX = "GSM6752591_"
CONTROL = "NO-TARGET"
MIN_CONTROLS_PER_LIBRARY = 4
MIN_CELLS_PER_TARGET_POOL = 12
TRAIN_CELLS_PER_TARGET = 64
EVAL_CELLS_PER_TARGET_POOL = 32
FEATURE_COUNT = 256
FOLD_COUNT = 3
SEED = 20261122
UNSEEN_TARGET = "unseen_genetic_target"
KNOWN_TARGET = "known_genetic_target_cross_pool"


def source_archive(manifest):
    source = json.loads(manifest.read_text(encoding="utf-8"))
    if source["source_id"] != "O07" or source["acquisition_status"] != "acquired" or len(source["files"]) != 1:
        raise ValueError("expected the verified O07 acquisition manifest")
    record = source["files"][0]
    path = Path(record["path"])
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError("O07 archive differs from the acquisition manifest")
    return path, sha.hexdigest()


def open_member(archive, name, mode):
    return gzip.open(archive.extractfile(PREFIX + name), mode, encoding="utf-8-sig" if mode == "rt" else None)


def read_metadata(archive):
    with open_member(archive, "on_target_cell_metadata.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    with open_member(archive, "whole_txome_sgRNA_sample_name_barcode_table.csv.gz", "rt") as stream:
        pool_rows = list(csv.DictReader(stream))
    library_to_pool = {row["whole_transcriptome_fastq"]: row["sgRNA_readout_fastq"] for row in pool_rows}
    if len(library_to_pool) != len(pool_rows):
        raise ValueError("ambiguous transcriptome library to guide-readout pool map")
    with open_member(archive, "on_target_whole_tx.Barcodes.tsv.gz", "rt") as stream:
        barcodes = [row.strip() for row in stream]
    cells = [row["cell_names"] for row in rows]
    if cells != barcodes or len(cells) != len(set(cells)):
        raise ValueError("whole-transcriptome matrix and metadata barcodes differ")
    libraries = [cell.split(".", 1)[0] for cell in cells]
    pools = [library_to_pool[library] for library in libraries]
    targets = [row["target_genes"] for row in rows]
    counts = Counter(zip(pools, targets))
    guides = Counter(row["target"] for row in rows)
    per_library = defaultdict(list)
    for index, (library, target) in enumerate(zip(libraries, targets)):
        if target == CONTROL:
            per_library[library].append(index)
    controls = {library: indices for library, indices in per_library.items() if len(indices) >= MIN_CONTROLS_PER_LIBRARY}
    usable = [i for i, name in enumerate(libraries) if name in controls]
    return np.array(cells), np.array(libraries), np.array(pools), np.array(targets), counts, guides, controls, usable


def matched_panel(pools, targets, usable):
    grouped = defaultdict(list)
    for i in usable:
        if targets[i] != CONTROL:
            grouped[pools[i], targets[i]].append(i)
    eligible = defaultdict(set)
    for (pool, target), ids in grouped.items():
        if len(ids) >= MIN_CELLS_PER_TARGET_POOL:
            eligible[pool].add(target)
    ordered = sorted(eligible, key=lambda pool: (-len(eligible[pool]), pool))
    selected = []
    for pool in ordered:
        if pool[:6] not in {p[:6] for p in selected}:
            selected.append(pool)
        if len(selected) == 3:
            break
    if len(selected) != 3:
        raise ValueError("need one query pool and two support pools from distinct collection labels")
    shared = sorted(set.intersection(*(eligible[pool] for pool in selected)))
    if len(shared) < FOLD_COUNT:
        raise ValueError("insufficient measured genetic targets across the independent pools")
    return grouped, selected[0], selected[1:], shared


def expression_matrix(archive, expected_cells):
    with open_member(archive, "on_target_whole_tx.Genes.tsv.gz", "rt") as stream:
        genes = np.array([row.strip() for row in stream])
    with open_member(archive, "on_target_whole_tx_count_matrix.mtx.gz", "rb") as stream:
        with threadpool_limits(limits=4):
            counts = mmread(stream)
    if counts.shape != (len(genes), expected_cells) or counts.data.min() < 0 or any(genes == ""):
        raise ValueError("whole-transcriptome matrix does not match gene/cell metadata")
    molecules = int(counts.data.sum())
    raw_shape = list(counts.shape)
    measured_entries = int(counts.nnz)
    unique, inverse = np.unique(genes, return_inverse=True)
    from scipy.sparse import coo_matrix

    matrix = coo_matrix((counts.data.astype(np.float32), (counts.col, inverse[counts.row])),
                        shape=(expected_cells, len(unique))).tocsr()
    libs = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any(libs <= 0):
        raise ValueError("whole-transcriptome matrix has an empty cell library")
    matrix = matrix.multiply((10000 / libs)[:, None]).tocsr()
    matrix.data = np.log1p(matrix.data)
    metrics = {"raw_cells": expected_cells, "raw_gene_rows": raw_shape[0], "unique_gene_symbols": len(unique),
               "raw_nonzero_entries": measured_entries, "raw_umis": molecules,
               "duplicate_gene_rows_collapsed": raw_shape[0] - len(unique)}
    return matrix, unique, metrics


def sample(ids, cap, rng):
    return np.sort(rng.choice(ids, min(cap, len(ids)), replace=False))


def paired_rows(ids, libraries, controls, rng):
    matches = np.array([rng.choice(controls[libraries[i]]) for i in ids], dtype=np.int64)
    return matches


def known_target_partitions(panel, pools, targets, usable, evaluation_pools):
    evaluation_dates = {pool[:6] for pool in evaluation_pools}
    by_date = defaultdict(lambda: defaultdict(list))
    for index in usable:
        date = pools[index][:6]
        if date not in evaluation_dates:
            by_date[date][targets[index]].append(index)
    if len(by_date) != 2:
        raise ValueError("O07 known-target split expects two additional collection dates")
    panel = sorted(target for target in panel if all(
        len(rows.get(target, ())) >= MIN_CELLS_PER_TARGET_POOL for rows in by_date.values()))
    if not panel:
        raise ValueError("No O07 targets are measured on all five collection dates")
    dates = sorted(by_date, key=lambda date: (-sum(len(by_date[date][target]) for target in panel), date))
    return panel, by_date[dates[0]], by_date[dates[1]]


def fit_arrays(matrix, selected, libraries, controls, targets, features, rng):
    references = paired_rows(selected, libraries, controls, rng)
    return {"expression": matrix[selected][:, features].toarray(), "targets": targets[selected],
            "controls": matrix[references][:, features].toarray()}, references


def prepare(manifest, output, variant=UNSEEN_TARGET):
    path, sha = source_archive(manifest)
    with tarfile.open(path) as archive:
        cells, libraries, pools, targets, pool_counts, guides, controls, usable = read_metadata(archive)
        groups, query, support, panel = matched_panel(pools, targets, usable)
        matrix, genes, metrics = expression_matrix(archive, len(cells))
    print("O07 matrix loaded", metrics, flush=True)
    excluded_pools = {query, *support}
    candidate_training = [i for i in usable if pools[i] not in excluded_pools]
    sources = defaultdict(list)
    for i in candidate_training:
        sources[targets[i]].append(i)
    validation = None
    if variant == KNOWN_TARGET:
        panel, sources, validation = known_target_partitions(panel, pools, targets, usable, (query, *support))
        split = [panel]
    else:
        split = np.array_split(np.random.default_rng(SEED).permutation(panel), FOLD_COUNT)
    frozen = {"source": "O07", "task": "B", "variant": variant,
              "independent_origin": "GSE218566", "archive_sha256": sha, "target_type": "endpoint",
              "budget_unit": "author sgRNA readout pool from a distinct collection label",
              "pools_are_not_independent_study_origins": True,
              "support_reveal_order": support, "query_pool": query, "budgets": [0, 1, 2],
              "primary_metric": "budget_auc", "query_metric": "energy_distance",
              "allowed_inputs": ["requested target symbol", "matched same-library no-target reference cells",
                                 "earlier purchased support pools with targeted responses"],
              "source_filter": "Keep cells whose transcriptome library has at least four measured no-target cells",
              "scope_selection": "Rank pools by count of targets with at least 12 measured cells, break ties by ID, and take distinct collection labels",
              "fit_cells_per_target_limit": TRAIN_CELLS_PER_TARGET,
              "support_and_query_cells_per_target_pool_limit": EVAL_CELLS_PER_TARGET_POOL,
              "measurement": "log1p(normalize total UMI per whole-transcriptome cell to 10000) after summing duplicate gene symbols",
              "feature_selection": "descending log-expression variance computed exclusively in the initial training partition",
              "seed": SEED, "source_counts": {**metrics, "target_groups": dict(Counter(targets)),
                  "all_guide_counts": dict(guides), "all_transcriptome_library_counts": dict(Counter(libraries)),
                  "all_readout_pool_counts": dict(Counter(pools)), "cells_with_matched_controls": len(usable),
                  "query_panel_targets": len(panel), "all_target_pool_counts": {pool: {gene: pool_counts[pool, gene]
                   for gene in sorted(set(targets)) if (pool, gene) in pool_counts} for pool in sorted(set(pools))}},
              "folds": {}}
    if validation is not None:
        frozen["scope_selection"] += (". Retain targets with at least 12 cells on both other collection dates. "
                                      "Fit on the date with more eligible target cells, validate on the other date.")

    data_files = {}
    for fold, heldout in enumerate(split, 1):
        rng = np.random.default_rng(SEED + fold)
        test = set(heldout)
        train_targets = sorted(test if validation is not None else set(sources) - test)
        training = np.array([i for gene in train_targets for i in sources[gene]], dtype=np.int64)
        train_expression = matrix[training]
        variance = np.asarray(train_expression.power(2).mean(axis=0) - np.square(train_expression.mean(axis=0))).ravel()
        features = np.lexsort((genes, -variance))[:FEATURE_COUNT]
        sampled_train = np.concatenate([sample(sources[gene], TRAIN_CELLS_PER_TARGET, rng) for gene in train_targets])
        fit, train_refs = fit_arrays(matrix, sampled_train, libraries, controls, targets, features, rng)
        train_centroid = np.asarray(train_expression.mean(axis=0)).ravel()[features]
        fit["training_mean"] = train_centroid
        sampled = {pool: np.concatenate([sample(groups[pool, gene], EVAL_CELLS_PER_TARGET_POOL, rng)
                                         for gene in sorted(test)]) for pool in (query, *support)}
        data_files[fold] = {"fit": fit}
        fold_points = {}
        for pool, ids in sampled.items():
            matching = paired_rows(ids, libraries, controls, rng)
            step = "query" if pool == query else f"support-{support.index(pool) + 1}"
            data_files[fold][f"{step}-inputs"] = {"controls": matrix[matching][:, features].toarray(),
                                                   "targets": targets[ids]}
            data_files[fold][f"{step}-truth"] = {"expression": matrix[ids][:, features].toarray()}
            fold_points[step] = {"pool": pool, "sampled_cell_ids": cells[ids].tolist(),
                                 "matched_control_cell_ids": cells[matching].tolist()}
        target_key = "heldout_targets" if validation is None else "query_targets"
        frozen["folds"][fold] = {"initial_training_pools": sorted(set(pools[training])), target_key: sorted(test),
                                 "training_targets": train_targets, "initial_training_cells": len(training),
                                 "training_sample_cell_ids": cells[sampled_train].tolist(),
                                 "training_matched_control_ids": cells[train_refs].tolist(),
                                 "features": genes[features].tolist(), "evaluation_points": fold_points}
        if validation is not None:
            validation_rng = np.random.default_rng(SEED + FOLD_COUNT + fold)
            selected = np.concatenate([sample(validation[gene], TRAIN_CELLS_PER_TARGET, validation_rng) for gene in train_targets])
            data_files[fold]["validation"], references = fit_arrays(
                matrix, selected, libraries, controls, targets, features, validation_rng)
            frozen["folds"][fold]["validation"] = {"pools": sorted(set(pools[selected])),
                "sampled_cell_ids": cells[selected].tolist(), "matched_control_cell_ids": cells[references].tolist()}

    write_json(output / "run-spec.json", frozen, freeze=True)
    for fold, files in data_files.items():
        for name, values in files.items():
            write_array(output / f"fold-{fold}.{name}.npz", **values)
    print("O07 frozen", len(panel), "query targets", len(split), "folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=(UNSEEN_TARGET, KNOWN_TARGET), default=UNSEEN_TARGET)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.manifest, args.output, args.variant)


if __name__ == "__main__":
    main()
