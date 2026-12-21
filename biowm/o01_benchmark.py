"""Freeze and evaluate the A549 whole-transcriptome time course from sci-fate."""

import argparse
from collections import Counter
import csv
import fcntl
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re
import tarfile

import numpy as np
from scipy.io import mmread

from .bergen_benchmark import write_json
from .interfaces import (DataCard, ObservationBlock, ObservedTarget, SourceCounts, SourceFile,
                         TaskCard, build_prediction_request)
from .o02_benchmark import (FIT_CELLS_PER_TIME, SCORED_CELLS, SEED, Population, file_sha256,
                            rank_genes, run_native, sample, write_array)


SOURCE = "O01"
ORIGIN = "geo:GSE131351"
VERSION = "GSE131351-GSM3770930-processed-supplement"
CONVERSION = "o01-a549-a2-v1"
VARIANT = "a549_held_out_time"
ACCESSION = "GSM3770930"
MEMBER_PREFIX = f"{ACCESSION}_A549_"
MEASUREMENT = "whole_transcriptome"
TIMES = (0, 120, 240, 360, 480, 600)
FOLDS = {480: TIMES[:4], 600: TIMES[:5]}


def checked_archive(manifest):
    source = json.loads(manifest.read_text())
    if source["source_id"] != SOURCE or source["acquisition_status"] != "acquired":
        raise ValueError("O01 requires the complete archived GEO supplement")
    entry, = source["files"]
    if entry["file"] != "GSE131351_RAW.tar":
        raise ValueError("unexpected O01 archive")
    archive = manifest.parent.parent / "raw" / SOURCE / entry["file"]
    if archive.stat().st_size != entry["bytes"] or file_sha256(archive) != entry["sha256"]:
        raise ValueError("the sci-fate archive differs from its acquisition receipt")
    return archive, entry


def read_csv(archive, suffix):
    with gzip.open(archive.extractfile(MEMBER_PREFIX + suffix + ".txt.gz"), "rt") as stream:
        return list(csv.DictReader(stream))


def read_counts(path):
    with tarfile.open(path) as archive:
        cells = read_csv(archive, "cell_annotate")
        newly_synthesized = read_csv(archive, "cell_annotate_newly_synthesised")
        ids = [row["sample"] for row in cells]
        if len(ids) != len(set(ids)) or [(row["sample"], row["treatment_time"]) for row in cells] != [
                (row["sample"], row["treatment_time"]) for row in newly_synthesized]:
            raise ValueError("A549 cell IDs or treatment-time annotations do not match across the releases")
        minute = np.array([int(re.fullmatch(r"(\d+)h", row["treatment_time"])[1]) * 60 for row in cells])
        groups = np.array([cell.split(".")[0] for cell in ids])
        genes = tuple(row["gene_id"] for row in read_csv(archive, "gene_annotate"))
        if tuple(sorted(set(minute))) != TIMES or len(set(genes)) != len(genes):
            raise ValueError("unexpected GEO A549 time grid or gene IDs")
        with gzip.open(archive.extractfile(MEMBER_PREFIX + "gene_count.txt.gz"), "rb") as stream:
            counts = mmread(stream).T.tocsr()
    if counts.shape != (len(ids), len(genes)) or np.any(counts.data < 0):
        raise ValueError("invalid A549 whole-transcriptome counts")
    return ids, minute, groups, genes, counts


def population(counts, ids, genes, mask):
    subset = counts[np.flatnonzero(mask)]
    sizes = np.asarray(subset.sum(axis=1)).ravel()
    if np.any(sizes <= 0):
        raise ValueError("the released cell library has no counts")
    expression = subset.multiply((10000 / sizes)[:, None]).tocsr()
    expression.data = np.log1p(expression.data)
    return Population(tuple(np.asarray(ids)[mask]), genes, expression, int(sizes.sum()))


def prepare(manifest, output):
    path, raw = checked_archive(manifest)
    ids, minute, groups, genes, counts = read_counts(path)
    held_out = sorted(set(groups))[2::3]
    is_query_index = np.isin(groups, held_out)
    training = {t: population(counts, ids, genes, (minute == t) & ~is_query_index) for t in TIMES[:-1]}
    truth = {t: population(counts, ids, genes, (minute == t) & is_query_index) for t in FOLDS}
    spec = {"source": SOURCE, "task": "A2", "version": VERSION, "conversion": CONVERSION, "variant": VARIANT,
            "archive_sha256": raw["sha256"], "geo_accession": ACCESSION, "context": "A549",
            "measurement": "log1p(10000 * whole-transcriptome count / cell library size)",
            "time_unit": "minute", "samples": {t: int((minute == t).sum()) for t in TIMES},
            "raw_cells": len(ids), "raw_genes": len(genes), "matched_annotation_rows": len(ids),
            "partition": "strictly earlier snapshots and nonoverlapping published cell-ID prefixes",
            "fit_cell_id_prefixes": sorted(set(groups) - set(held_out)), "query_cell_id_prefixes": held_out,
            "seed": SEED, "feature_selection": "fit snapshots only, pooled variance with gene-ID tie break",
            "fit_cells_per_time": FIT_CELLS_PER_TIME, "scored_cells": SCORED_CELLS, "metric": "energy_distance",
            "visible_measurement": MEASUREMENT, "visible_context_keys": [], "visible_action_channels": [],
            "folds": {}}
    arrays = {}
    for target, times in FOLDS.items():
        selected = rank_genes([training[t] for t in times])
        fit_matrices, fit_cells = {}, {}
        for t in times:
            fit_matrices[f"t{t}"], fit_cells[t] = sample(training[t], selected, FIT_CELLS_PER_TIME,
                                                        SEED + target * 1000 + t)
        test, test_ids = sample(truth[target], selected, SCORED_CELLS, SEED + target * 1000 + target)
        spec["folds"][target] = {"train_minutes": times, "target_minute": target, "train_cell_ids": fit_cells,
                                "test_cell_ids": test_ids, "selected_gene_ids": [genes[i] for i in selected]}
        arrays[target] = fit_matrices, test
    spec_path = output / "run-spec.json"
    write_json(spec_path, spec, freeze=True)
    for target, (fit_matrices, test) in arrays.items():
        fit_path = output / f"fold-{target}.fit.npz"
        truth_path = output / f"fold-{target}.truth.npz"
        write_array(fit_path, **fit_matrices)
        write_array(truth_path, expression=test)
        write_json(output / f"dataset-fold-{target}.json", {"acquisition_manifest": str(manifest.resolve()),
                   "target_minute": target, "run_spec_sha256": file_sha256(spec_path),
                   "matrices": {item.name: file_sha256(item) for item in (fit_path, truth_path)}}, freeze=True)
    print(f"{SOURCE} prepared {len(ids)} cells, {len(genes)} genes and {len(FOLDS)} held-out time points", flush=True)


class O01Adapter:
    @staticmethod
    @lru_cache(maxsize=len(FOLDS))
    def fold(manifest):
        desc = json.loads(manifest.read_text())
        spec_path = manifest.parent / "run-spec.json"
        if file_sha256(spec_path) != desc["run_spec_sha256"]:
            raise ValueError("sci-fate run specification changed after the freeze")
        spec = json.loads(spec_path.read_text())
        path, raw = checked_archive(Path(desc["acquisition_manifest"]))
        if (spec["source"], spec["variant"], spec["archive_sha256"]) != (SOURCE, VARIANT, raw["sha256"]):
            raise ValueError("sci-fate processed samples differ from the frozen archive")
        target = desc["target_minute"]
        fold = spec["folds"][str(target)]
        if target != fold["target_minute"] or tuple(fold["train_minutes"]) != FOLDS[target]:
            raise ValueError("sci-fate fold does not preserve the training time window")
        return path, raw, spec, fold, desc

    def data_card(self, manifest):
        path, raw, spec, _, _ = self.fold(manifest)
        file = SourceFile(raw["upstream_url"], path, raw["sha256"], "GEO processed public supplement")
        counts = SourceCounts(conditions=1, action_programs=1, cells=spec["raw_cells"],
                              samples=len(spec["samples"]), task_instances=len(FOLDS))
        return DataCard(SOURCE, ORIGIN, VERSION, CONVERSION, "NCBI GEO public data terms", (file,), counts,
                        "Homo sapiens", {MEASUREMENT: "library normalized log1p counts"}, "min",
                        ("treatment_time", "sample_id_prefix"), "Unpaired populations at each sampled time.",
                        "Recorded expression snapshots through the request origin supply the inputs.",
                        "Training and query time points and cell-ID prefixes are disjoint within each fold.",
                        "The GEO A549 treatment series defines the cohort.",
                        "Whole-transcriptome and newly synthesized annotations share cell IDs. The latter is archived.",
                        ("A2",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A2", VARIANT):
            raise KeyError((task, variant))
        _, _, _, fold, _ = self.fold(manifest)
        times, target = fold["train_minutes"], fold["target_minute"]
        return TaskCard(task, variant, CONVERSION, "population", "held_out_time_and_cell_id_prefix", "energy_distance",
                        {"distance": "Euclidean", "scored_cells": SCORED_CELLS, "seed": SEED},
                        (MEASUREMENT,), (), (), tuple(fold["selected_gene_ids"]), "min",
                        (float(target - times[-1]),), (float(times[-1] - times[0]),), {})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        _, _, _, fold, desc = self.fold(manifest)
        times, target = fold["train_minutes"], fold["target_minute"]
        names = card.target_features

        def read(role, keys, size):
            name = f"fold-{target}.{role}.npz"
            path = manifest.parent / name
            if file_sha256(path) != desc["matrices"][name]:
                raise ValueError("the frozen sci-fate matrices changed")
            with np.load(path, allow_pickle=False) as matrix:
                values = [matrix[key] for key in keys]
            if any(array.shape != (size, len(names)) or not np.isfinite(array).all() for array in values):
                raise ValueError("invalid sci-fate sample shape")
            return values

        fit = read("fit", [f"t{t}" for t in times], FIT_CELLS_PER_TIME)
        history = [ObservationBlock(MEASUREMENT, float(t), float(t), block, names) for t, block in zip(times, fit)]
        if partition == "train":
            cases = [(history[:i], t, fit[i]) for i, t in enumerate(times) if i]
        elif partition == "test":
            observed, = read("truth", ["expression"], SCORED_CELLS)
            cases = [(history, target, observed)]
        else:
            raise ValueError(f"unknown sci-fate partition {partition}")
        for prefix, t, observed in cases:
            key = f"{SOURCE}/{target}/{partition}/{t}min"
            future = (float(t),)
            request = build_prediction_request(key, "population", prefix[-1].sampled_at, future, prefix, (), {},
                                               observation_channels=card.observation_channels, action_channels=(),
                                               context_keys=(), target_features=names)
            yield request, ObservedTarget(key, f"{ACCESSION}/{t}", "population", future, names, (observed,))


def adapter():
    return O01Adapter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--inputs", type=Path)
    parser.add_argument("--method", choices=("B09", "B10"))
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    if bool(options.method) != bool(options.inputs):
        parser.error("--method and --inputs are required together")
    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if options.manifest:
            prepare(options.manifest, options.output)
            return
        for target in FOLDS:
            desc = options.inputs / f"dataset-fold-{target}.json"
            next(adapter().examples(desc, "A2", VARIANT, "test"))
        run_native(options.inputs, options.output, options.method, source=SOURCE, folds=FOLDS, variant=VARIANT)


if __name__ == "__main__":
    main()
