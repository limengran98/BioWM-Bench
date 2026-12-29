"""Freeze measured Tahoe plates for fixed-reveal Task C and score retention independently."""

import argparse
from collections import defaultdict
import fcntl
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from acquire_share import atomic_json
from audit_tahoe_metadata import read
from prepare_tahoe_b_pilot import (
    CELLS, encode_cohorts, expression_release, load_membership, plate_groups, read_expression, select_cells,
)


VARIANT = "fixed_reveal_plates_v1"
GROUPS = 16
BUDGETS = (0, 1, 2)


def order(value):
    return sha256(f"{VARIANT}:{value}".encode()).digest()


def plan_folds(frozen, membership):
    by_plate, vehicles = plate_groups(membership)
    available = defaultdict(set)
    for plate, groups in by_plate.items():
        for key in groups:
            available[key].add(plate)

    folds = {}
    for query, frozen_fold in frozen["folds"].items():
        other_plates = set(frozen_fold["train_plates"])
        options = []
        for feedback in combinations(sorted(other_plates, key=order), 2):
            common = by_plate[query].keys() & by_plate[feedback[0]].keys() & by_plate[feedback[1]].keys()
            for retention in other_plates.difference(feedback):
                reserved = {query, retention, *feedback}
                groups = [key for key in common & by_plate[retention].keys() if available[key] - reserved]
                options.append((feedback, retention, groups))
        feedback, retention, eligible = min(options, key=lambda row: (-len(row[2]), order((row[0], row[1]))))
        if len(eligible) < 2 * GROUPS:
            raise ValueError(f"Cannot separate Tahoe query and retention groups on {query}")
        selected = sorted(eligible, key=order)[:2 * GROUPS]
        reserved = {query, retention, *feedback}
        groups = []
        for i, key in enumerate(selected):
            condition, line = key
            fit = min(available[key] - reserved, key=order)
            current = i < GROUPS
            roles = {"query": query, "feedback_1": feedback[0], "feedback_2": feedback[1]} if current else {
                "retention": retention,
            }
            groups.append({"cohort": "query" if current else "retention", "condition": condition,
                           "cell_line": line, "fit_plate": fit, "fit": by_plate[fit][key],
                           "measured": {role: by_plate[plate][key] for role, plate in roles.items()},
                           "controls": {role: [well["sample"] for well in vehicles[plate]] for role, plate in roles.items()}})
        folds[query] = {"query_plate": query, "retention_plate": retention, "feedback_plates": feedback,
                        "eligible_groups": len(eligible), "groups": groups}
    return folds


def required_counts(groups):
    counts = {}
    for group in groups:
        line = group["cell_line"]
        for sample in (group["fit"], *group["measured"].values()):
            counts[sample, line] = CELLS
        for wells in group["controls"].values():
            for sample in wells:
                counts[sample, line] = CELLS // 2
    return counts


def write_inputs(path, fold, cells, expression, revision, frozen_hash):
    groups = fold["groups"]
    fit = {(group["fit"], group["cell_line"]) for group in groups}
    panel, profiles = encode_cohorts(fit, cells, expression)
    matrices = {}
    for i, group in enumerate(groups):
        line = group["cell_line"]
        matrices[f"{i}_fit"] = profiles[group["fit"], line]
        for role, sample in group["measured"].items():
            matrices[f"{i}_{role}"] = profiles[sample, line]
            matrices[f"{i}_{role}_controls"] = np.concatenate([profiles[well, line] for well in group["controls"][role]])

    path.mkdir(parents=True, exist_ok=True)
    temporary = path / "inputs.tmp.npz"
    np.savez_compressed(temporary, **matrices)
    temporary.replace(path / "inputs.npz")
    atomic_json(path / "run-spec.json", {"source": "O09", "task": "C", "variant": VARIANT,
                "release_revision": revision, "frozen_membership_sha256": frozen_hash,
                "input_sha256": sha256((path / "inputs.npz").read_bytes()).hexdigest(),
                "cells_per_treatment": CELLS, "cells_per_control_sample": CELLS // 2, "budgets": BUDGETS,
                "genes": panel, **fold,
                "selected_cells": [{"sample": sample, "cell_line": line, "cells": [row[1] for row in selected]}
                                   for (sample, line), selected in sorted(cells.items())]})
    print(f"Prepared Tahoe C {fold['query_plate']} with feedback {', '.join(fold['feedback_plates'])}", flush=True)


def prepare(payload, output):
    frozen, frozen_hash, membership = load_membership(payload)
    folds = plan_folds(frozen, membership)
    paths = {plate: output / "folds" / plate / "inputs" for plate in folds}
    pending, required = {}, {}
    for plate, path in paths.items():
        spec_path = path / "run-spec.json"
        if spec_path.exists():
            spec = read(spec_path)
            plan = json.loads(json.dumps(folds[plate]))
            if (spec["variant"] != VARIANT or spec["frozen_membership_sha256"] != frozen_hash or
                    spec["input_sha256"] != sha256((path / "inputs.npz").read_bytes()).hexdigest() or
                    any(spec[key] != value for key, value in plan.items())):
                raise ValueError(f"Existing Tahoe C inputs differ from the frozen plan for {plate}")
            continue
        counts = required_counts(folds[plate]["groups"])
        for group, n in counts.items():
            if required.setdefault(group, n) != n:
                raise ValueError("Tahoe C has conflicting source group sample sizes")
        pending[plate] = counts

    if pending:
        root, shards = expression_release(payload, frozen)
        selected = select_cells(root, shards, required)
        vocab = set(pq.read_table(root / "metadata/gene_metadata.parquet", columns=["token_id"])[0].to_pylist())
        expression = read_expression(root, selected, vocab)
        for plate, counts in pending.items():
            cohort = {key: selected[key] for key in counts}
            write_inputs(paths[plate], folds[plate], cohort, expression, frozen["source_revision"], frozen_hash)

    atomic_json(output / "batch-spec.json", {"source": "O09", "task": "C", "variant": VARIANT,
                "frozen_membership_sha256": frozen_hash,
                "folds": {plate: sha256((path / "run-spec.json").read_bytes()).hexdigest() for plate, path in paths.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.payload.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
