"""Freeze same-harvest pulse-duration generalization on the O04 Figure 1 wells."""

import argparse
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import tarfile

import numpy as np

from .bergen_benchmark import write_json
from .interfaces import (Action, DataCard, ObservedTarget, SourceCounts, SourceFile, SplitMember, TaskCard,
                         build_prediction_request, validate_splits)
from .o02_benchmark import GENE_COUNT, SEED, Population, file_sha256, rank_genes, write_array
from .o04_benchmark import DAY, SOURCE, O04Adapter, archive_receipt


VARIANT = "pulse_same_harvest"
CONVERSION = "o04-pulse-duration-v1"
VERSION = "GSE239731-Figure1-Pulse"
ACCESSION = "GSM7670614_pulse-glia"
DURATIONS = tuple(range(6))
REPLICATES = ("A", "B", "C")
FOLDS = DURATIONS[1:]
BUDGETS = (0, 1, 2)
CELLS = 64
# Counts and labels agree with the author-annotated Figure 1 object.
COUNTS = (
    (530, 525, 438), (445, 440, 420), (420, 76, 227), (267, 276, 71), (265, 233, 300), (320, 311, 282),
)
OBSERVABLE_FEATURE = "nuclear_RNA"


def well_hash(day, replicate):
    off_days = 5 - day if day else 0
    return f"Ascl1:0:{day}:{off_days}:{replicate}:PLATE9"


def read_populations(path):
    from scripts.audit_o04_counts import by_id, hash_qc, read_csv, read_sparse

    with tarfile.open(path) as archive:
        cells = by_id(read_csv(archive, ACCESSION, "unfiltered_cell_metadata"), "cell")
        matrix, (genes, barcodes) = read_sparse(archive, ACCESSION)
    if list(barcodes) != list(cells) or len(set(genes)) != len(genes):
        raise ValueError("O04 Pulse expression axes differ from the release metadata")
    loci = {well_hash(day, replicate): [] for day in DURATIONS for replicate in REPLICATES}
    for i, row in enumerate(cells.values()):
        label = row["top_oligo"]
        if label in loci and hash_qc(row, 5):
            loci[label].append(i)
    populations = {}
    for day in DURATIONS:
        for replicate, expected in zip(REPLICATES, COUNTS[day], strict=True):
            label = well_hash(day, replicate)
            indices = loci[label]
            if len(indices) != expected:
                raise ValueError(f"O04 Pulse QC count differs for {label}")
            raw = matrix[:, indices].T.tocsr()
            totals = np.asarray(raw.sum(axis=1)).ravel()
            ids = tuple(barcodes[i] for i in indices)
            if not np.array_equal(totals, [float(cells[cell]["n.umi"]) for cell in ids]):
                raise ValueError(f"O04 Pulse UMI totals differ for {label}")
            expr = raw.multiply((10000 / totals)[:, None]).tocsr()
            expr.data = np.log1p(expr.data)
            populations[label] = Population(ids, tuple(genes), expr, int(totals.sum()))
    return populations


def make_fold(populations, heldout):
    rng = np.random.default_rng(SEED + heldout)
    sample = {well: np.sort(rng.choice(len(p.cells), CELLS, replace=False)) for well, p in populations.items()}
    division = {"fit": [well_hash(day, r) for day in DURATIONS if day != heldout for r in REPLICATES[:2]],
                "validation": [well_hash(day, REPLICATES[-1]) for day in DURATIONS if day != heldout],
                "withheld": [well_hash(heldout, r) for r in REPLICATES]}
    groups = {well_hash(day, r): day for day in DURATIONS for r in REPLICATES}
    validate_splits(
        [SplitMember(well, role, {"well": well, "duration": str(groups[well])})
         for role, wells in division.items() for well in wells],
        ("well",), held_out_keys=(("duration",),), held_out_partitions=("withheld",),
    )
    if set(division["withheld"]) != {well for well, duration in groups.items() if duration == heldout}:
        raise ValueError("All wells of the target pulse duration must be withheld")
    training = []
    for well in division["fit"]:
        population, rows = populations[well], sample[well]
        training.append(Population(tuple(population.cells[i] for i in rows), population.genes,
                                   population.expression[rows], population.counts))
    selected = rank_genes(training)
    features = [training[0].genes[i] for i in selected]
    ids = {well: [p.cells[i] for i in sample[well]] for well, p in populations.items()}
    if len({i for cells in ids.values() for i in cells}) != len(groups) * CELLS:
        raise ValueError("At least one sampled cell belongs to multiple O04 Pulse wells")
    cases = {query: [well for well in division["withheld"] if well != query] for query in division["withheld"]}
    detail = {"heldout_days": heldout, "group_scope": "interpolation" if heldout < max(FOLDS) else "extrapolation",
              "fit": division["fit"], "validation": division["validation"], "support_by_query": cases,
              "days_by_well": groups, "features": features, "cell_ids_by_well": ids}
    arrays = {role: {well: populations[well].expression[sample[well]][:, selected].toarray().astype(np.float32)
                     for well in wells}
              for role, wells in division.items()}
    return detail, arrays


def prepare(manifest, output):
    path, raw = archive_receipt(manifest)
    if file_sha256(path) != raw["sha256"]:
        raise ValueError("O04 GEO archive differs from the acquisition receipt")
    populations = read_populations(path)
    details = {day: make_fold(populations, day) for day in FOLDS}
    spec = {"source": SOURCE, "task": "B", "variant": VARIANT, "archive_sha256": raw["sha256"],
            "harvest_minute": 5 * DAY, "time_unit": "minute", "source_wells": len(populations),
            "source_cells": sum(len(p.cells) for p in populations.values()), "independent_origins": 1,
            "budgets": BUDGETS, "budget_unit": "one distinct target-duration well", "cells_per_well": CELLS,
            "sampling_seed": SEED, "quality": "Figure 1 Pulse hashes; strict UMI > 500 and hash ratio > 5",
            "visibility": "Only the preannounced duration and the source-training controls at zero support.",
            "scope": "Within a single plate and release cohort; rotating wells are not separate experiments.",
            "folds": {day: detail for day, (detail, _) in details.items()}}
    spec_path = output / "run-spec.json"
    write_json(spec_path, spec, freeze=True)
    for day, (_, arrays) in details.items():
        checksum = {}
        for role, values in arrays.items():
            file = output / f"fold-{day}.{role}.npz"
            write_array(file, **values)
            checksum[file.name] = file_sha256(file)
        write_json(output / f"dataset-fold-{day}.json", {
            "task": "B", "heldout_days": day, "spec_sha256": file_sha256(spec_path),
            "acquisition_manifest": str(manifest.resolve()), "arrays": checksum,
        }, freeze=True)
    print(SOURCE, "Pulse", spec["source_cells"], "cells,", spec["source_wells"],
          "wells,", len(details) * len(REPLICATES), "rotating queries", flush=True)


@lru_cache(maxsize=len(FOLDS))
def checked_fold(manifest):
    pointer = json.loads(manifest.read_text(encoding="utf-8"))
    source, raw = archive_receipt(Path(pointer["acquisition_manifest"]))
    spec_path = manifest.parent / "run-spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if (file_sha256(spec_path) != pointer["spec_sha256"] or
            (spec["source"], spec["task"], spec["variant"], spec["archive_sha256"]) != (
                SOURCE, "B", VARIANT, raw["sha256"])):
        raise ValueError("O04 Pulse spec differs from the frozen release")
    details = spec["folds"][str(pointer["heldout_days"])]
    return source, raw, spec, details, pointer


def load_arrays(manifest, role):
    _, _, _, detail, pointer = checked_fold(manifest)
    filename = f"fold-{detail['heldout_days']}.{role}.npz"
    file = manifest.parent / filename
    if file_sha256(file) != pointer["arrays"][filename]:
        raise ValueError(f"Changed O04 Pulse array: {filename}")
    with np.load(file, allow_pickle=False) as data:
        arrays = dict(data)
    expected = detail["support_by_query"] if role == "withheld" else detail[role]
    if arrays.keys() != set(expected) or any(
        v.shape != (CELLS, GENE_COUNT) or not np.isfinite(v).all() for v in arrays.values()
    ):
        raise ValueError(f"Invalid O04 Pulse well coordinates in {filename}")
    return arrays


class O04PulseAdapter(O04Adapter):
    def data_card(self, manifest):
        if json.loads(manifest.read_text(encoding="utf-8")).get("task") != "B":
            return super().data_card(manifest)
        path, raw, spec, _, _ = checked_fold(manifest)
        recording = SourceFile(raw["upstream_url"], path, raw["sha256"], "GEO processed supplement")
        counts = SourceCounts(independent_experiments=1, conditions=len(DURATIONS), action_programs=len(DURATIONS),
                              cells=spec["source_cells"], samples=spec["source_wells"],
                              paired_cells=0, task_instances=len(FOLDS) * len(REPLICATES))
        return DataCard(SOURCE, "geo:GSE239731", VERSION, CONVERSION, "NCBI GEO public data terms", (recording,),
                        counts, "Mus musculus", {OBSERVABLE_FEATURE: "library-normalized log1p UMI abundance"},
                        "min", ("well_hash", "pulse_duration"), "unpaired same-harvest wells",
                        spec["visibility"], "all wells harvested on day 5",
                        "Plate 9 and source-training untreated control wells", spec["quality"], ("B",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("B", VARIANT):
            return super().task_card(manifest, task, variant)
        _, _, spec, detail, _ = checked_fold(manifest)
        return TaskCard("B", VARIANT, CONVERSION, "population", "heldout_duration_and_well", "budget_auc",
                        {"point_metric": "energy_distance", "cells_per_well": CELLS, "support_budgets": BUDGETS},
                        (), (), ("Ascl1",), tuple(detail["features"]), "min",
                        (float(spec["harvest_minute"]),), (), {},
                        {"budget_unit": spec["budget_unit"], "scope": detail["group_scope"]})

    def examples(self, manifest, task, variant, partition):
        if (task, variant) != ("B", VARIANT):
            yield from super().examples(manifest, task, variant, partition)
            return
        card = self.task_card(manifest, task, variant)
        _, _, spec, detail, _ = checked_fold(manifest)
        role = {"train": "fit", "validation": "validation", "test": "withheld"}[partition]
        target = (float(spec["harvest_minute"]),)
        for well, expression in load_arrays(manifest, role).items():
            duration = detail["days_by_well"][well]
            schedule = (Action("Ascl1", 0.0, duration * DAY, 1, 0.0, scheduled_at=0.0),) if duration else ()
            key = f"{SOURCE}/pulse/{detail['heldout_days']}/{partition}/{well}"
            request = build_prediction_request(key, "population", 0.0, target, (), schedule, {},
                                               observation_channels=card.observation_channels,
                                               action_channels=card.action_channels, context_keys=card.context_keys,
                                               target_features=card.target_features)
            yield request, ObservedTarget(key, well, "population", target, card.target_features, (expression,))


def adapter():
    return O04PulseAdapter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.manifest, args.output)


if __name__ == "__main__":
    main()
