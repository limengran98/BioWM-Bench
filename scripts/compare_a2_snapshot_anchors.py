"""Score persistence from the earliest and latest observed A2 snapshots."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from biowm.o02_benchmark import SEED, file_sha256, population_distance


INPUTS = {"O01": "a2-a549-v1", "O02": "a2-kcl-v1"}


def load_populations(path, descriptor, keys):
    if file_sha256(path) != descriptor["matrices"][path.name]:
        raise ValueError(f"Frozen population has changed: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return [archive[key] for key in keys]


def compare(runs, draws):
    for source, variant in INPUTS.items():
        directory = runs / source / variant
        spec = json.loads((directory / "run-spec.json").read_bytes())
        if spec["source"] != source or spec["task"] != "A2" or spec.get("seed", SEED) != SEED:
            raise ValueError(f"Unexpected frozen protocol: {directory}")
        for label, fold in sorted(spec["folds"].items(), key=lambda item: int(item[0])):
            target = int(label)
            train_minutes = tuple(map(int, fold["train_minutes"]))
            train_ids = {cell for snapshot in fold["train_cell_ids"].values() for cell in snapshot}
            if (train_minutes[0] != 0 or max(train_minutes) >= target
                    or train_ids.intersection(fold["test_cell_ids"])):
                raise ValueError(f"Training and held-out population overlap in {source} fold {label}")
            descriptor = json.loads((directory / f"dataset-fold-{label}.json").read_bytes())
            truth, = load_populations(directory / f"fold-{label}.truth.npz", descriptor, ["expression"])
            first, latest = train_minutes[0], train_minutes[-1]
            initial, recent = load_populations(
                directory / f"fold-{label}.fit.npz", descriptor, [f"t{first}", f"t{latest}"],
            )
            for draw in range(draws):
                seed = SEED + target + draw
                scores = []
                for population in (initial, recent):
                    indices = np.random.default_rng(seed).choice(len(population), len(truth), replace=False)
                    scores.append(population_distance(truth, population[indices]))
                yield (source, target, first, latest, seed, *scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=1)
    options = parser.parse_args()
    if options.draws < 1:
        parser.error("--draws must be positive")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("source_id", "target_minute", "initial_minute", "latest_minute", "seed",
                     "initial_persistence", "latest_persistence"))
    writer.writerows(compare(options.runs, options.draws))


if __name__ == "__main__":
    main()
