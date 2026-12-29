"""Prepare gene-group population forecasts from verified O03 untargeted libraries."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import gzip
import hashlib
from pathlib import Path
import tarfile

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from .bergen_benchmark import write_json
from .evidence import read_document
from .grouped_prefix import checked_files
from .interfaces import (ContextValue, DataCard, ObservationBlock, ObservedTarget, SourceCounts,
                         SplitMember, TaskCard, build_prediction_request, validate_splits)
from .o02_benchmark import GENE_COUNT, Population, file_sha256, rank_genes, write_array


SOURCE = "O03"
ORIGIN = "GSE250559"
VERSION = "GSE250558-untargeted"
CONVERSION = "o03-untargeted-a2-v1"
VARIANT = "known_guide_held_out_replicate_and_time"
LICENSE = "NCBI GEO public release"
MEASUREMENT = "untargeted_gene_expression"
CONTEXT = "guide_target"
ARCHIVE = "GSE250558_RAW.tar"
GUIDES = "GSE250558_feature_ref.csv.gz"
HOURS = (6, 12, 18)
MIN_CELLS = 32
LIBRARIES = {
    (hour, replicate): (f"Hek{hour}h" + ("_R2" if replicate == 2 else ""),
                        f"GSM{7981571 + offset}", f"GSM{7981577 + offset}")
    for offset, (hour, replicate) in enumerate((hour, replicate) for hour in HOURS for replicate in (1, 2))
}


@dataclass(frozen=True)
class Library:
    population: Population
    targets: np.ndarray
    raw_cells: int


@lru_cache(maxsize=2)
def released_files(manifest):
    return tuple(checked_files(manifest, SOURCE, (ARCHIVE, GUIDES)))


def guide_reference(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    mapping = {row["id"]: row["target_gene_name"] for row in rows}
    if len(rows) != len(mapping) or len(mapping) != 112 or not all(mapping.values()):
        raise ValueError("The O03 guide reference differs from the audited release")
    return mapping


def read_library(archive, library, rna_accession, guide_accession, guides):
    prefix = f"{library}_untargeted"
    with gzip.open(archive.extractfile(f"{guide_accession}_{prefix}.protospacer_calls_per_cell.csv.gz"),
                   "rt", encoding="utf-8") as stream:
        calls = list(csv.DictReader(stream))
    targets = {}
    for call in calls:
        if call["num_features"] == "1":
            label = call["cell_barcode"]
            if label in targets or int(call["num_umis"]) <= 0:
                raise ValueError(f"Invalid single-guide assignment in {library}: {label}")
            targets[label] = guides[call["feature_call"]]

    with h5py.File(archive.extractfile(f"{rna_accession}_{prefix}.count_matrix.h5"), "r") as document:
        matrix = document["matrix"]
        barcodes = matrix["barcodes"][:].astype(str)
        features = matrix["features"]
        rna = np.flatnonzero(features["feature_type"][:].astype(str) == "Gene Expression")
        genes = tuple(features["id"][:].astype(str)[rna].tolist())
        rows = np.flatnonzero(np.isin(barcodes, tuple(targets)))
        shape = tuple(int(width) for width in matrix["shape"][:])
        if len(set(barcodes)) != len(barcodes) or len(set(genes)) != 36601 or shape[1] != len(barcodes):
            raise ValueError(f"Invalid RNA features or cell identifiers in {library}")
        # 10x stores feature-by-cell CSC, so the same arrays are cell-by-feature CSR.
        raw = csr_matrix((matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]), shape=shape[::-1])
        counts = raw[rows][:, rna].astype(np.float32)
    counts.sum_duplicates()
    depths = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    if np.any(depths <= 0) or counts.data.min() < 0:
        raise ValueError(f"Zero or invalid RNA library size in {library}")
    counts.data *= np.repeat((10000.0 / depths).astype(np.float32), np.diff(counts.indptr))
    np.log1p(counts.data, out=counts.data)
    cells = tuple(barcodes[rows].tolist())
    return Library(Population(cells, genes, counts, int(depths.sum())),
                   np.array([targets[cell] for cell in cells]), len(barcodes))


def snapshot(library, selected, groups):
    return {group: library.population.expression[library.targets == group][:, selected].toarray() for group in groups}


def source_splits(fit_replicate, test_replicate):
    roles = {(6, fit_replicate): "fit_origin", (12, fit_replicate): "fit_target",
             (6, test_replicate): "query_origin", (18, test_replicate): "truth"}
    members = [SplitMember(LIBRARIES[key][1], "train" if role.startswith("fit") else "test",
                           {"replicate": str(key[1])}) for key, role in roles.items()]
    validate_splits(members, ("replicate",))
    return {role: LIBRARIES[key][1] for key, role in roles.items()}


def prepare(manifest, output):
    spec_path = output / "run-spec.json"
    if spec_path.exists():
        for fold in (1, 2):
            checked_fold(output / f"fold-{fold}.json")
        return
    files = {file.local_path.name: file for file in released_files(manifest)}
    guides = guide_reference(files[GUIDES].local_path)
    with tarfile.open(files[ARCHIVE].local_path, "r:") as archive:
        libraries = {key: read_library(archive, *names, guides) for key, names in LIBRARIES.items()}

    genes = libraries[(6, 1)].population.genes
    groups = sorted(set(guides.values()))
    raw_count = sum(library.raw_cells for library in libraries.values())
    used = sum(len(library.population.cells) for library in libraries.values())
    counts = {key: Counter(library.targets.tolist()) for key, library in libraries.items()}
    if (raw_count, used, len(groups)) != (123141, 59662, 25) or any(
            lib.population.genes != genes or min(counts[key].get(group, 0) for group in groups) < MIN_CELLS
            for key, lib in libraries.items()):
        raise ValueError("O03 gene order or population coverage differs from the independent archive audit")

    folds = {}
    for fold, (fit_replicate, test_replicate) in enumerate(((1, 2), (2, 1)), start=1):
        fit = [libraries[(hour, fit_replicate)] for hour in HOURS[:2]]
        test = [libraries[(hour, test_replicate)] for hour in (HOURS[0], HOURS[-1])]
        selected = rank_genes([library.population for library in fit])
        matrices = dict(zip(("fit_origin", "fit_target", "query_origin", "truth"),
                            (snapshot(library, selected, groups) for library in fit + test)))
        hashes, shapes = {}, {}
        for role, populations in matrices.items():
            filename = f"fold-{fold}.{role}.npz"
            write_array(output / filename, **populations)
            hashes[filename] = file_sha256(output / filename)
            shapes[role] = {group: len(population) for group, population in populations.items()}
        folds[str(fold)] = {"fit_replicate": fit_replicate, "query_replicate": test_replicate,
                            "libraries": source_splits(fit_replicate, test_replicate),
                            "selected_gene_ids": [genes[i] for i in selected], "matrix_sha256": hashes,
                            "cells_by_role_and_guide_target": shapes}
        write_json(output / f"fold-{fold}.json", {"fold": fold, "acquisition_manifest": str(manifest)}, freeze=True)
    inventory = {LIBRARIES[key][1]: {"hours": key[0], "replicate": key[1], "library": LIBRARIES[key][0],
                                    "raw_cells": libraries[key].raw_cells, "single_guide_counts": counts[key],
                                    "selected_cell_order_sha256": hashlib.sha256(
                                        "\n".join(libraries[key].population.cells).encode()).hexdigest()}
                 for key in LIBRARIES}
    write_json(spec_path, {"source": SOURCE, "task": "A2", "variant": VARIANT, "version": VERSION,
                           "conversion": CONVERSION, "track": "controlled", "time_unit": "h", "origin_hour": HOURS[0],
                           "fit_target_hour": HOURS[1], "query_target_hour": HOURS[2], "library_inventory": inventory,
                           "archive_sha256": {name: file.sha256 for name, file in files.items()},
                           "raw_cells": raw_count, "single_guide_cells": used, "groups": groups, "folds": folds,
                           "source_code_sha256": file_sha256(Path(__file__)),
                           "measurement": "log1p(10000 * untargeted RNA count / total untargeted RNA count per cell)",
                           "feature_selection": "128 highest pooled variances from training-replicate 6h and 12h cells",
                           "input": "one 6h population and its known guide target; no query replicate 12h measurements",
                           "label": "independent unpaired cells with the same guide target at the measured target hour",
                           "score": "Euclidean energy distance, macro within each complete guide panel and across folds"}, freeze=True)
    print(f"O03 A2 froze {len(groups)} guide groups over six libraries and two held-out-replicate folds", flush=True)


@lru_cache(maxsize=4)
def checked_fold(manifest):
    descriptor = read_document(manifest)
    spec = read_document(manifest.parent / "run-spec.json")
    files = released_files(Path(descriptor["acquisition_manifest"]))
    if ((spec["source"], spec["task"], spec["conversion"], spec["variant"]) != (SOURCE, "A2", CONVERSION, VARIANT)
            or spec["archive_sha256"] != {file.local_path.name: file.sha256 for file in files}
            or spec["source_code_sha256"] != file_sha256(Path(__file__))):
        raise ValueError("O03 source or conversion differs from the frozen preparation")
    fold = descriptor["fold"]
    split = spec["folds"][str(fold)]
    if split["libraries"] != source_splits(split["fit_replicate"], split["query_replicate"]):
        raise ValueError("O03 library assignment differs from the published time split")
    return spec, files, fold, split


def snapshot_file(directory, fold, split, role):
    path = directory / f"fold-{fold}.{role}.npz"
    if file_sha256(path) != split["matrix_sha256"][path.name]:
        raise ValueError(f"O03 {role} matrix changed after the freeze")
    with np.load(path, allow_pickle=False) as archive:
        snapshots = {group: archive[group] for group in archive.files}
    sizes = split["cells_by_role_and_guide_target"][role]
    if snapshots.keys() != sizes.keys() or any(
            x.shape != (sizes[group], GENE_COUNT) or not np.isfinite(x).all() or (x < 0).any()
            for group, x in snapshots.items()):
        raise ValueError(f"Invalid O03 {role} population coordinates")
    return snapshots


class O03Adapter:
    def data_card(self, manifest):
        spec, files, _, _ = checked_fold(manifest)
        return DataCard(SOURCE, ORIGIN, VERSION, CONVERSION, LICENSE, files,
                        SourceCounts(independent_experiments=2, conditions=len(spec["groups"]), cells=spec["raw_cells"],
                                     samples=len(spec["library_inventory"]), prediction_windows=2 * len(spec["groups"]),
                                     task_instances=1),
                        "Homo sapiens", {MEASUREMENT: "log1p RNA counts per 10,000 UMI"}, "h", ("replicate", "library"),
                        "One measurement per cell; populations grouped by observed single guide.",
                        "The source population's guide target is visible at the forecast origin.",
                        "6h visibility, 12h training label and 18h held-out label.",
                        "Non-Targeting and Safe_Cutter control labels stay separate.",
                        "GEO library ID namespaces RNA and guide joins. Multi-guide cells are inventoried separately.",
                        ("A2",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A2", VARIANT):
            raise KeyError((task, variant))
        _, _, _, split = checked_fold(manifest)
        return TaskCard(task, variant, CONVERSION, "population", "held_out_time_and_replicate", "energy_distance",
                        {"aggregation": "guide target then replicate fold"}, (MEASUREMENT,), (CONTEXT,), (),
                        tuple(split["selected_gene_ids"]), "h", (12.0,), (0.0,), {})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        spec, _, fold, split = checked_fold(manifest)
        if partition not in {"train", "test"}:
            raise ValueError("Use an O03 train or test partition")
        origin_role, target_role = ("fit_origin", "fit_target") if partition == "train" else ("query_origin", "truth")
        past = snapshot_file(manifest.parent, fold, split, origin_role)
        measured = snapshot_file(manifest.parent, fold, split, target_role)
        start = float(spec["origin_hour"])
        future = (float(spec["fit_target_hour"] if partition == "train" else spec["query_target_hour"]),)
        for group in spec["groups"]:
            key = f"{SOURCE}/{fold}/{partition}/{group}"
            observation = ObservationBlock(MEASUREMENT, start, start, past[group], card.target_features)
            request = build_prediction_request(key, "population", start, future, (observation,), (),
                                               {CONTEXT: ContextValue(group, start)}, observation_channels=(MEASUREMENT,),
                                               action_channels=(), context_keys=(CONTEXT,), target_features=card.target_features)
            yield request, ObservedTarget(key, split["libraries"][target_role], "population", future,
                                          card.target_features, (measured[group],))


def adapter():
    return O03Adapter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.manifest.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
