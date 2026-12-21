"""Freeze unpaired RNA snapshots from the public O06 endpoint pool."""

import argparse
from functools import lru_cache
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.io import mmread

from .bergen_benchmark import write_json
from .grouped_prefix import checked_files
from .interfaces import (DataCard, ObservationBlock, ObservedTarget, SourceCounts, TaskCard,
                         build_prediction_request)
from .o02_benchmark import (FIT_CELLS_PER_TIME, GENE_COUNT, SCORED_CELLS, SEED, Population,
                            file_sha256, rank_genes, sample, write_array)


SOURCE = "O06"
ARCHIVE = "GSE200690_RAW.tar"
SHA256 = "84d9494cc8bc452e0ec84f230546c8c71a90f6d7939da70a3377b493174bb1a0"
VERSION = "GSE200690-EndTimePoint-processed"
VARIANT = "endpoint_pool_held_out_time"
CONVERSION = "o06-endpoint-rna-a2-v1"
LICENSE = "NCBI GEO public data terms"
MEASUREMENT = "whole_transcriptome"
TIMES = (0, 60, 360, 960)
FOLDS = {360: TIMES[:2], 960: TIMES[:3]}
COUNTS = {0: 718, 60: 783, 360: 522, 960: 1840}
ASSAYS = {"RNA": "GSM6042322", "HTO": "GSM6042323", "SurfaceMarker": "GSM6042324", "Cytokine": "GSM6042325"}
AUTHOR_CODE = "https://doi.org/10.5281/zenodo.7759288"
AUTHOR_CODE_SHA256 = "4eb342a1857ea9cd3bd8c15f3879424ca934d1171162f9e9b4d8fa26ad240546"


@lru_cache(maxsize=2)
def source_file(manifest):
    file, = checked_files(manifest, SOURCE, (ARCHIVE,))
    if file.sha256 != SHA256:
        raise ValueError("O06 acquisition differs from the pinned GEO archive")
    return file


def member(archive, assay, name, extension="tsv"):
    prefix = f"{ASSAYS[assay]}_EndTimePoint_ProcessedData_EndTimePoint_{assay}"
    return gzip.open(archive.extractfile(f"{prefix}_{name}.{extension}.gz"), "rb")


def lines(archive, assay, name):
    with member(archive, assay, name) as stream:
        return [row.decode().strip() for row in stream]


def matrix(archive, assay, n_cells, n_features):
    with member(archive, assay, "matrix", "mtx") as stream:
        values = mmread(stream).T.tocsr()
    if values.shape != (n_cells, n_features) or np.any(values.data < 0):
        raise ValueError(f"Unexpected O06 {assay} count matrix")
    values.eliminate_zeros()
    return values


def populations(file):
    with tarfile.open(file.local_path) as archive:
        cells = {key: [row.removesuffix("-1") for row in lines(archive, key, "barcodes")] for key in ASSAYS}
        if any(len(ids) != len(set(ids)) for ids in cells.values()):
            raise ValueError("O06 endpoint barcodes must be unique within each modality")
        common = set.intersection(*(set(ids) for ids in cells.values()))
        features = [tuple(row.split("\t")) for row in lines(archive, "RNA", "features")]
        genes, symbols, types = zip(*features, strict=True)
        if len(genes) != len(set(genes)) or set(types) != {"Gene Expression"}:
            raise ValueError("Unexpected O06 gene annotation")
        rna = matrix(archive, "RNA", len(cells["RNA"]), len(genes))
        tags = [value.split("-", 1)[0] for value in lines(archive, "HTO", "features")]
        if tags != [*(f"Hashtag{i}_B2M" for i in range(1, 5)), "unmapped"]:
            raise ValueError("O06 endpoint HTO rows differ from the author time map")
        hto = matrix(archive, "HTO", len(cells["HTO"]), len(tags))[:, :-1].toarray()

    by_barcode = dict(zip(cells["HTO"], hto, strict=True))
    empty_tags = np.zeros(len(TIMES), dtype=hto.dtype)
    tags_in_rna = np.array([by_barcode[cell] if cell in common else empty_tags for cell in cells["RNA"]])
    ordered = np.sort(tags_in_rna, axis=1)
    lead, runner_up = ordered[:, -1], ordered[:, -2]
    library = np.asarray(rna.sum(axis=1)).ravel()
    mitochondria = np.array([symbol.startswith("MT-") for symbol in symbols])
    mt_counts = np.asarray(rna[:, mitochondria].sum(axis=1)).ravel()
    eligible = (lead >= 20) & (lead >= 10 * np.maximum(runner_up, 1))
    eligible &= (rna.getnnz(axis=1) > 200) & (20 * mt_counts < library)
    assigned = tags_in_rna.argmax(axis=1)
    snapshots = {}
    for tag, minute in enumerate(TIMES):
        rows = np.flatnonzero(eligible & (assigned == tag))
        if len(rows) != COUNTS[minute]:
            raise ValueError(f"O06 endpoint count changed at {minute} minutes")
        counts = rna[rows]
        expression = counts.multiply((10000.0 / library[rows])[:, None]).tocsr()
        expression.data = np.log1p(expression.data)
        snapshots[minute] = Population(tuple(cells["RNA"][i] for i in rows), genes, expression, int(library[rows].sum()))
    return snapshots, {key: len(ids) for key, ids in cells.items()}, len(common)


def prepare(manifest, output):
    file = source_file(manifest)
    snapshots, modality_sizes, common = populations(file)
    spec = {"source": SOURCE, "task": "A2", "track": "controlled", "version": VERSION, "variant": VARIANT,
            "conversion": CONVERSION, "license": LICENSE, "archive_sha256": file.sha256, "geo_accessions": ASSAYS,
            "author_code": AUTHOR_CODE, "author_code_sha256": AUTHOR_CODE_SHA256,
            "author_time_map_file": "Fig. S5A,C_Demultiplexing.txt", "time_unit": "minute", "samples": COUNTS,
            "modality_cell_counts": modality_sizes, "all_modality_join_count": common,
            "cohort": "GEO endpoint pool with four author-mapped time tags and no released donor-level membership",
            "cell_selection": "four-way barcode join, top HTO count at least 20 and ten times the next, "
                              "over 200 expressed genes and under five percent mitochondrial counts",
            "measurement": "log1p(10000 * RNA count / cell library size)",
            "feature_selection": "pooled variance on strictly earlier snapshots with gene-ID tie break",
            "fit_cells_per_time": FIT_CELLS_PER_TIME, "scored_cells": SCORED_CELLS, "seed": SEED,
            "visible_action_channels": [], "visible_context_keys": [], "visible_measurement": MEASUREMENT,
            "metric": "energy_distance", "folds": {}}
    arrays = {}
    for target, earlier in FOLDS.items():
        features = rank_genes([snapshots[t] for t in earlier])
        train, fit_ids = {}, {}
        for minute in earlier:
            train[f"t{minute}"], fit_ids[minute] = sample(snapshots[minute], features, FIT_CELLS_PER_TIME,
                                                         SEED + 1000 * target + minute)
        truth, query_ids = sample(snapshots[target], features, SCORED_CELLS, SEED + 1000 * target + target)
        if set(query_ids) & {cell for ids in fit_ids.values() for cell in ids}:
            raise ValueError("O06 endpoint targets overlap the earlier sampled cells")
        spec["folds"][target] = {"target_minute": target, "train_minutes": earlier,
                                 "selected_gene_ids": [snapshots[earlier[0]].genes[i] for i in features],
                                 "train_cell_ids": fit_ids, "test_cell_ids": query_ids}
        arrays[target] = (train, truth)

    output.mkdir(parents=True, exist_ok=True)
    path = output / "run-spec.json"
    write_json(path, spec, freeze=True)
    for target, (train, truth) in arrays.items():
        fit, query = (output / f"fold-{target}.{role}.npz" for role in ("fit", "truth"))
        descriptor = output / f"dataset-fold-{target}.json"
        if not descriptor.is_file():
            write_array(fit, **train)
            write_array(query, expression=truth)
        write_json(descriptor, {"acquisition_manifest": str(manifest), "target_minute": target,
                                "run_spec_sha256": file_sha256(path),
                                "matrices": {p.name: file_sha256(p) for p in (fit, query)}}, freeze=True)
    print(f"O06 {sum(COUNTS.values()):,} mapped RNA profiles, fold targets {tuple(FOLDS)} minutes", flush=True)


@lru_cache(maxsize=4)
def checked_fold(manifest):
    document = json.loads(manifest.read_text())
    path = manifest.parent / "run-spec.json"
    if file_sha256(path) != document["run_spec_sha256"]:
        raise ValueError("O06 protocol changed after freezing")
    spec = json.loads(path.read_text())
    file = source_file(Path(document["acquisition_manifest"]))
    target = document["target_minute"]
    fold = spec["folds"][str(target)]
    if (spec["source"], spec["variant"], spec["archive_sha256"], tuple(fold["train_minutes"])) != (
            SOURCE, VARIANT, file.sha256, FOLDS[target]) or fold["target_minute"] != target:
        raise ValueError("O06 target or source differs from the frozen protocol")
    return file, target, fold, document


def read_matrices(manifest, partition):
    _, target, fold, document = checked_fold(manifest)
    keys, size = {"fit": ([f"t{minute}" for minute in fold["train_minutes"]], FIT_CELLS_PER_TIME),
                  "truth": (["expression"], SCORED_CELLS)}[partition]
    path = manifest.parent / f"fold-{target}.{partition}.npz"
    if file_sha256(path) != document["matrices"][path.name]:
        raise ValueError("O06 matrices differ from the frozen split")
    with np.load(path, allow_pickle=False) as archive:
        arrays = [archive[key] for key in keys]
    if any(array.shape != (size, GENE_COUNT) or not np.isfinite(array).all() for array in arrays):
        raise ValueError("Unexpected O06 matrix shape or nonfinite entries")
    return arrays


class O06Adapter:
    def data_card(self, manifest):
        file, _, _, _ = checked_fold(manifest)
        counts = SourceCounts(cells=sum(COUNTS.values()), samples=len(TIMES), task_instances=len(FOLDS))
        return DataCard(SOURCE, "geo:GSE200690", VERSION, CONVERSION, LICENSE, (file,), counts, "Homo sapiens",
                        {MEASUREMENT: "library normalized log1p RNA counts"}, "min", ("collection_time",),
                        "Unpaired expression snapshots within the published endpoint pool.",
                        "Only earlier expression is visible to models.", "Four author-mapped sampling times.",
                        "Time-extrapolation within one published pool.", "The released cell-level donor mapping is unresolved.",
                        ("A2",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A2", VARIANT):
            raise KeyError((task, variant))
        _, target, fold, _ = checked_fold(manifest)
        earlier = fold["train_minutes"]
        return TaskCard(task, variant, CONVERSION, "population", "held_out_time", "energy_distance",
                        {"distance": "Euclidean", "scored_cells": SCORED_CELLS, "seed": SEED},
                        (MEASUREMENT,), (), (), tuple(fold["selected_gene_ids"]), "min",
                        (target - earlier[-1],), (earlier[-1] - earlier[0],), {})

    def examples(self, manifest, task, variant, partition):
        names = self.task_card(manifest, task, variant).target_features
        _, target, fold, _ = checked_fold(manifest)
        fit = read_matrices(manifest, "fit")
        history = [ObservationBlock(MEASUREMENT, float(t), float(t), values, names)
                   for t, values in zip(fold["train_minutes"], fit, strict=True)]
        if partition == "train":
            cases = [(history[:i], item.sampled_at, item.values) for i, item in enumerate(history) if i]
        elif partition == "test":
            truth, = read_matrices(manifest, "truth")
            cases = [(history, float(target), truth)]
        else:
            raise ValueError(f"Unknown O06 partition {partition}")
        for prefix, when, truth in cases:
            key = f"{SOURCE}/{target}/{partition}/{when:g}min"
            request = build_prediction_request(key, "population", prefix[-1].sampled_at, (when,), prefix, (), {},
                                               observation_channels=(MEASUREMENT,), action_channels=(),
                                               context_keys=(), target_features=names)
            yield request, ObservedTarget(key, f"GSE200690/endpoints/{when:g}min", "population", (when,), names, (truth,))


def adapter():
    return O06Adapter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.manifest.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
