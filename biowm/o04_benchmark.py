"""Freeze the six observed Timecourse populations in GSE239731 for A2."""

import argparse
from functools import lru_cache
import fcntl
import json
from pathlib import Path
import tarfile

import numpy as np

from .bergen_benchmark import write_json
from .interfaces import (Action, DataCard, ObservationBlock, ObservedTarget, SourceCounts, SourceFile,
                         TaskCard, build_prediction_request)
from .o02_benchmark import (GENE_COUNT, MEASUREMENT, SCORED_CELLS, SEED, Population, file_sha256, rank_genes,
                            write_array)


SOURCE = "O04"
VERSION = "GSE239731-Figure1-Timecourse"
VARIANT = "timecourse"
CONVERSION = "o04-timecourse-wells-v1"
ACCESSION = "GSM7670613_timecourse-glia"
ARCHIVE_SHA256 = "d54ba47beb0df74b8aa7b14f33f32f8770357aaf765084b996767e318ba4badc"
DAY = 1440
# These hashes and counts were reconciled to the author-annotated Figure 1 object.
WELLS = {
    0: {"P0:B1:PLATE2": 415, "TC0:A1:PLATE2": 249},
    DAY: {"P1:B2:PLATE2": 669, "TC1:A2:PLATE2": 620},
    2 * DAY: {"P2:B3:PLATE2": 326, "TC2:A3:PLATE2": 466},
    3 * DAY: {"P3:B4:PLATE2": 463, "TC3:A4:PLATE2": 765},
    4 * DAY: {"P4:B5:PLATE2": 757, "TC4:A5:PLATE2": 619},
    5 * DAY: {"P5:B6:PLATE2": 363, "TC5:A6:PLATE2": 554},
}
FOLDS = {target: tuple(t for t in WELLS if t < target) for target in (4 * DAY, 5 * DAY)}
FIT_CELLS_PER_WELL = 224
FIT_CELLS_PER_TIME = FIT_CELLS_PER_WELL * 2
SCORED_CELLS_PER_WELL = SCORED_CELLS // 2


def archive_receipt(manifest):
    source = json.loads(manifest.read_text(encoding="utf-8"))
    if source["source_id"] != SOURCE or source["acquisition_status"] != "acquired" or len(source["files"]) != 1:
        raise ValueError("Expected the verified O04 GEO archive manifest")
    raw, = source["files"]
    path = Path(raw["path"])
    if raw["sha256"] != ARCHIVE_SHA256 or path.stat().st_size != raw["bytes"]:
        raise ValueError("The O04 archive does not match the pinned release")
    return path, raw


def read_well_populations(path):
    from scripts.audit_o04_counts import by_id, hash_qc, read_csv, read_sparse

    with tarfile.open(path) as archive:
        cells = by_id(read_csv(archive, ACCESSION, "unfiltered_cell_metadata"), "cell")
        matrix, (genes, barcodes) = read_sparse(archive, ACCESSION)
    if list(cells) != list(barcodes):
        raise ValueError("O04 count columns differ from the released cell metadata")
    requested = {label: count for wells in WELLS.values() for label, count in wells.items()}
    positions = {label: [] for label in requested}
    for i, row in enumerate(cells.values()):
        label = row["top_oligo"]
        if label in positions and hash_qc(row, 4):
            positions[label].append(i)
    populations = {}
    for label, idx in positions.items():
        if len(idx) != requested[label]:
            raise ValueError(f"O04 raw QC does not reproduce Figure 1 well {label}")
        raw = matrix[:, idx].T.tocsr()
        total = np.asarray(raw.sum(axis=1)).ravel()
        ids = tuple(barcodes[i] for i in idx)
        published_umis = np.array([float(cells[cell]["n.umi"]) for cell in ids])
        if not np.array_equal(total, published_umis):
            raise ValueError(f"O04 raw UMI totals differ for {label}")
        expression = raw.multiply((10000 / total)[:, None]).tocsr()
        expression.data = np.log1p(expression.data)
        populations[label] = Population(ids, tuple(genes), expression, int(total.sum()))
    return populations


def prepare(manifest, output):
    path, raw = archive_receipt(manifest)
    if file_sha256(path) != raw["sha256"]:
        raise ValueError("The O04 archive changed since acquisition")
    populations = read_well_populations(path)
    spec = {
        "source": SOURCE, "task": "A2", "variant": VARIANT, "archive_sha256": raw["sha256"],
        "author_publication": "https://doi.org/10.7554/eLife.92091.3", "time_unit": "minute",
        "clock_origin": "nominal induction onset, Figure 1D continuous exposure; day 0 is the untreated baseline",
        "samples": WELLS, "fit_cells_per_time": FIT_CELLS_PER_TIME, "scored_cells": SCORED_CELLS,
        "raw_cells": sum(len(p.cells) for p in populations.values()), "raw_genes": len(next(iter(populations.values())).genes),
        "metric": "energy_distance", "seed": SEED, "independent_origins": 1,
        "scope": "Within the published six-time-point panel; one Timecourse plate and two wells per time",
        "features": "Full-library log1p per 10000; pooled variance ranking on sampled training cells only",
        "quality_selection": "Author Figure 1 wells; strict UMI >500 and hash ratio >4",
        "sampling": "Equal allocation per well, without replacement, fixed for all models and both replays",
        "folds": {},
    }
    arrays = {}
    for target, times in FOLDS.items():
        rng = np.random.default_rng(SEED + target)
        sampled = {}
        for minute in (*times, target):
            count = SCORED_CELLS_PER_WELL if minute == target else FIT_CELLS_PER_WELL
            for label in WELLS[minute]:
                pop = populations[label]
                idx = np.sort(rng.choice(len(pop.cells), count, replace=False))
                sampled[label] = Population(tuple(pop.cells[i] for i in idx), pop.genes, pop.expression[idx], pop.counts)
        selected = rank_genes([sampled[label] for minute in times for label in WELLS[minute]])

        def stack(minute):
            return np.concatenate([sampled[label].expression[:, selected].toarray() for label in WELLS[minute]]
                                  ).astype(np.float32)

        spec["folds"][str(target)] = {
            "train_minutes": list(times), "target_minute": target,
            "selected_gene_ids": [next(iter(populations.values())).genes[i] for i in selected],
            "train_well_labels": {minute: list(WELLS[minute]) for minute in times},
            "test_well_labels": list(WELLS[target]),
            "sampled_cell_ids_by_well": {label: pop.cells for label, pop in sampled.items()},
        }
        arrays[target] = {f"t{minute}": stack(minute) for minute in times}, stack(target)
    spec_path = output / "run-spec.json"
    write_json(spec_path, spec, freeze=True)
    for target, (fit, truth) in arrays.items():
        paths = [output / f"fold-{target}.{role}.npz" for role in ("fit", "truth")]
        write_array(paths[0], **fit)
        write_array(paths[1], expression=truth)
        write_json(output / f"dataset-fold-{target}.json", {
            "acquisition_manifest": str(manifest.resolve()), "run_spec_sha256": file_sha256(spec_path),
            "target_minute": target, "arrays": {part.name: file_sha256(part) for part in paths},
        }, freeze=True)
    print(f"{SOURCE}: {spec['raw_cells']} cells, {len(populations)} wells, {len(FOLDS)} frozen forecasts", flush=True)


@lru_cache(maxsize=2)
def checked_fold(descriptor):
    index = json.loads(descriptor.read_text(encoding="utf-8"))
    spec_path = descriptor.parent / "run-spec.json"
    if file_sha256(spec_path) != index["run_spec_sha256"]:
        raise ValueError("O04 frozen split changed")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    path, raw = archive_receipt(Path(index["acquisition_manifest"]))
    if (spec["source"], spec["task"], spec["variant"], spec["archive_sha256"]) != (
        SOURCE, "A2", VARIANT, raw["sha256"]
    ):
        raise ValueError("O04 descriptor does not identify the accepted A2 task")
    target = index["target_minute"]
    fold = spec["folds"][str(target)]
    if target != fold["target_minute"] or list(FOLDS[target]) != fold["train_minutes"]:
        raise ValueError("O04 training times must precede the held-out time")
    return path, raw, spec, fold, index


class O04Adapter:
    def data_card(self, manifest):
        path, raw, spec, _, _ = checked_fold(manifest)
        origin = SourceFile(raw["upstream_url"], path, raw["sha256"], "GEO processed supplement")
        counts = SourceCounts(conditions=len(WELLS), action_programs=1, cells=spec["raw_cells"],
                              samples=sum(map(len, WELLS.values())), task_instances=len(FOLDS))
        return DataCard(SOURCE, "geo:GSE239731", VERSION, CONVERSION, "NCBI GEO public data terms", (origin,), counts,
                        "Mus musculus", {MEASUREMENT: "library-normalized log1p UMI abundance"}, "min",
                        ("collection_minute", "well_hash"), "unpaired nuclei, whole times held out",
                        spec["clock_origin"], spec["features"], spec["scope"], spec["quality_selection"], ("A2",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A2", VARIANT):
            raise KeyError((task, variant))
        _, _, _, fold, _ = checked_fold(manifest)
        times, target = fold["train_minutes"], fold["target_minute"]
        return TaskCard(task, variant, CONVERSION, "population", "held_out_time", "energy_distance",
                        {"distance": "Euclidean", "scored_cells": SCORED_CELLS},
                        (MEASUREMENT,), (), ("continuous_Ascl1",), tuple(fold["selected_gene_ids"]), "min",
                        (float(target - times[-1]),), (float(times[-1] - times[0]),), {})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        _, _, _, fold, index = checked_fold(manifest)
        times, target = fold["train_minutes"], fold["target_minute"]

        def load(role, keys, size):
            file = manifest.parent / f"fold-{target}.{role}.npz"
            if file_sha256(file) != index["arrays"][file.name]:
                raise ValueError(f"O04 frozen array changed: {file.name}")
            with np.load(file, allow_pickle=False) as data:
                values = [data[key] for key in keys]
            if any(matrix.shape != (size, GENE_COUNT) or not np.isfinite(matrix).all() for matrix in values):
                raise ValueError(f"Invalid O04 population matrix in {file.name}")
            return values

        populations = load("fit", [f"t{minute}" for minute in times], FIT_CELLS_PER_TIME)
        names = card.target_features
        history = [ObservationBlock(MEASUREMENT, float(t), float(t), pop, names)
                   for t, pop in zip(times, populations, strict=True)]
        if partition == "train":
            cases = [(history[:i], t, populations[i]) for i, t in enumerate(times) if i]
        elif partition == "test":
            observed, = load("truth", ["expression"], SCORED_CELLS)
            cases = [(history, target, observed)]
        else:
            raise ValueError(f"Unknown O04 split {partition}")
        for prefix, time, observed in cases:
            key, forecasts = f"{SOURCE}/{target}/{partition}/{time}min", (float(time),)
            request = build_prediction_request(
                key, card.target_type, prefix[-1].sampled_at, forecasts, prefix,
                (Action("continuous_Ascl1", 0.0, None, 1, 0.0, scheduled_at=0.0),), {},
                observation_channels=card.observation_channels, action_channels=card.action_channels,
                context_keys=card.context_keys, target_features=names,
            )
            yield request, ObservedTarget(key, f"{ACCESSION}/{time}min", card.target_type, forecasts, names, (observed,))


def adapter():
    return O04Adapter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.manifest, args.output)


if __name__ == "__main__":
    main()
