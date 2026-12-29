"""Freeze ComboSciPlex whole-well perturbation, support, and query folds."""

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from .bergen_benchmark import write_json
from .o02_benchmark import write_array


CONTROL = "DMSO"
SEED = 20261122
GENES = 256
TRAIN_PER_WELL = 256
MEASURE_PER_WELL = 64


def checked_records(manifest):
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if document["source_id"] != "O08" or document["acquisition_status"] != "acquired" or len(document["files"]) != 3:
        raise ValueError("expected the verified O08 file manifest")
    files = {}
    hashes = {}
    for record in document["files"]:
        path = Path(record["path"])
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError(f"O08 file differs from manifest: {path.name}")
        files[path.name] = path
        hashes[path.name] = sha.hexdigest()
    return files, hashes


def expression_data(files):
    with gzip.open(files["GSE206741_cell_metadata.tsv.gz"], "rt") as stream:
        cells = list(csv.DictReader(stream, delimiter="\t"))
    with gzip.open(files["GSE206741_gene_metadata.tsv.gz"], "rt") as stream:
        genes = [row["id"] for row in csv.DictReader(stream, delimiter="\t")]
    with gzip.open(files["GSE206741_count_matrix.mtx.gz"], "rb") as stream, threadpool_limits(limits=4):
        counts = mmread(stream)
    cell_ids = np.array([cell["Cell"] for cell in cells])
    if counts.shape != (len(genes), len(cells)) or len(set(genes)) != len(genes) or len(set(cell_ids)) != len(cells):
        raise ValueError("O08 count matrix, genes, and cell IDs disagree")
    if counts.data.min() < 0:
        raise ValueError("O08 has negative count entries")
    matrix = counts.T.tocsr()
    counts_per_cell = np.asarray(matrix.sum(axis=1)).ravel()
    recorded_counts = np.array([int(float(cell["n.umi"])) for cell in cells])
    exact = int(np.sum(recorded_counts == counts_per_cell))
    if exact < len(cells) * 0.95:
        raise ValueError(f"only {exact}/{len(cells)} column sums match the published cell UMIs")
    factors = np.divide(10000, counts_per_cell, out=np.zeros(len(cells)), where=counts_per_cell > 0)
    expression = matrix.astype(np.float32).multiply(factors.astype(np.float32)[:, None]).tocsr()
    expression.data = np.log1p(expression.data)
    metadata = {"cells_in_matrix": len(cells), "gene_ids": len(genes), "matrix_entries": int(counts.nnz),
                "exact_cell_umi_matches": exact, "empty_cell_libraries": int(np.sum(counts_per_cell == 0)),
                "samples": dict(Counter(cell["sample"] for cell in cells))}
    return expression, np.array(genes), cells, cell_ids, counts_per_cell > 0, metadata


def arm(cell):
    drugs = sorted({cell["Drug1"].strip(), cell["Drug2"].strip()} - {CONTROL})
    return "+".join(drugs) if drugs else CONTROL


def well_order(well):
    return well[0], int(well[1:])


def prepare(manifest, output):
    files, hashes = checked_records(manifest)
    expression, genes, cells, ids, nonempty, metadata = expression_data(files)
    labels, wells = np.array([arm(c) for c in cells]), np.array([c["Well"] for c in cells])
    arm_wells = defaultdict(set)
    for condition, well in zip(labels, wells):
        arm_wells[condition].add(well)
    if set(map(len, arm_wells.values())) != {3} or len(set(wells)) != 3 * len(arm_wells):
        raise ValueError("each O08 arm must have exactly three unique wells")
    arms = sorted(arm_wells)
    combos = sorted(condition for condition in arms if "+" in condition)
    assigned = np.array_split(np.random.default_rng(SEED).permutation(combos), 3)
    spec = {"source": "O08", "task": "B", "variant": "combo_endpoint_heldout_combination",
            "origin": "GSE206741", "sha256_by_file": hashes, "scope": "A549 fixed endpoint, simultaneous combination",
            "source_counts": {**metadata, "arm_cells": dict(Counter(labels)), "well_cells": dict(Counter(wells)),
                              "unique_arms": len(arms), "unique_combinations": len(combos), "wells": len(set(wells))},
            "allowed_inputs": ["combination names", "relative fixed treatment code", "separate DMSO control wells",
                               "earlier measured support wells"],
            "dose_encoding": "Each non-DMSO agent gets a relative active indicator from fixed treatment arms",
            "measurement": "log1p(normalize complete UMI library to 10000)", "feature_fit": "initial train cells only",
            "budget_unit": "one measured treatment well per requested combination",
            "budget_levels_per_combination": [0, 1, 2], "primary_metric": "budget_auc", "base_metric": "energy_distance",
            "prepared_on_seed": SEED, "fit_cell_cap_per_well": TRAIN_PER_WELL, "measured_cell_cap_per_well": MEASURE_PER_WELL,
            "folds": {}}
    prepared = {}
    for i, heldout in enumerate(assigned):
        fold = i + 1
        rng = np.random.default_rng(SEED + fold)
        heldout = sorted(heldout)
        control_wells = sorted(arm_wells[CONTROL], key=well_order)
        train_wells = sorted(set(wells) - set.union(*(arm_wells[name] for name in heldout)) - {control_wells[i]})
        eligible = np.flatnonzero(np.isin(wells, train_wells) & nonempty)
        measured = expression[eligible]
        variances = np.asarray(measured.power(2).mean(axis=0) - np.square(measured.mean(axis=0))).ravel()
        features = np.lexsort((genes, -variances))[:GENES]
        fit = np.concatenate([sample_well(well, wells, nonempty, TRAIN_PER_WELL, rng) for well in train_wells])
        seen = {drug for name in set(labels[fit]) for drug in name.split("+")} - {CONTROL}
        availability = {name: sum(drug in seen for drug in name.split("+")) for name in heldout}
        supported = [name for name in heldout if availability[name] == 2]
        if not supported:
            raise ValueError("fold has no held-out combinations whose component treatments are known")
        order = {name: sorted(arm_wells[name], key=well_order) for name in heldout}
        fold_roles = {"query": i, "support-1": (i + 1) % 3, "support-2": (i + 2) % 3}
        prepared[fold] = {"fit": {"expression": expression[fit][:, features].toarray(), "conditions": labels[fit],
                                   "wells": wells[fit], "training_mean": np.asarray(measured.mean(axis=0)).ravel()[features]}}
        frozen_points = {}
        for role, position in fold_roles.items():
            indices = {name: sample_well(order[name][position], wells, nonempty, MEASURE_PER_WELL, rng) for name in supported}
            by_arm = np.concatenate(list(indices.values()))
            reference_pool = np.flatnonzero((wells == control_wells[position]) & nonempty)
            control_ids = np.concatenate([rng.choice(reference_pool, len(block), replace=False) for block in indices.values()])
            prepared[fold][role + "-inputs"] = {"conditions": labels[by_arm], "wells": wells[by_arm],
                                                "controls": expression[control_ids][:, features].toarray()}
            prepared[fold][role + "-truth"] = {"expression": expression[by_arm][:, features].toarray()}
            frozen_points[role] = {"wells": [order[name][position] for name in supported], "control_well": control_wells[position],
                                   "cell_ids": ids[by_arm].tolist(), "controls": ids[control_ids].tolist()}
        spec["folds"][fold] = {"training_wells": train_wells, "training_cell_ids": ids[fit].tolist(),
                               "features": genes[features].tolist(), "all_heldout_combinations": heldout,
                               "initially_seen_constituents": availability, "scored_two_seen_combinations": supported,
                               "evaluation_points": frozen_points}

    write_json(output / "run-spec.json", spec, freeze=True)
    for fold, arrays in prepared.items():
        for stage, result in arrays.items():
            write_array(output / f"fold-{fold}.{stage}.npz", **result)
    print("O08 frozen", metadata, "combinations", len(combos), "scorable", sum(
          len(fold["scored_two_seen_combinations"]) for fold in spec["folds"].values()), flush=True)


def sample_well(well, wells, nonempty, cap, rng):
    eligible = np.flatnonzero((wells == well) & nonempty)
    if not len(eligible):
        raise ValueError(f"empty O08 well: {well}")
    return np.sort(rng.choice(eligible, min(cap, len(eligible)), replace=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.manifest, args.output)


if __name__ == "__main__":
    main()
