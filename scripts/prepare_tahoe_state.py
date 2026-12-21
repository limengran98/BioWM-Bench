"""Add the fit-plate vehicle observations needed by the pinned State model."""

import argparse
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from acquire_share import atomic_json
from audit_tahoe_metadata import read
from prepare_tahoe_b_pilot import (
    CELLS, expression_release, load_membership, plate_groups, project_cohorts, read_expression, select_cells,
)


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(payload, reference, output, task="B"):
    frozen, digest, membership = load_membership(payload)
    proof = read(reference / "verification.json")
    status = {"B": "h100_plate_replays_verified", "C": "h100_plate_feedback_replays_verified"}[task]
    if (proof.get("task") != task or proof["status"] != status or proof["frozen_membership_sha256"] != digest or
            set(proof["folds"]) != set(frozen["folds"])):
        raise ValueError(f"Expected the replay-verified Tahoe {task} reference on all frozen plates")
    _, vehicles = plate_groups(membership)
    pending, receipts = {}, {}
    for plate, evidence in proof["folds"].items():
        spec_path = reference / "folds" / plate / "inputs/run-spec.json"
        spec = read(spec_path)
        if ((spec["task"], spec["query_plate"]) != (task, plate) or
                file_digest(spec_path) != evidence["frozen_run_spec_sha256"] or
                file_digest(spec_path.with_name("inputs.npz")) != spec["input_sha256"]):
            raise ValueError(f"Tahoe {task} input differs from the verified reference on {plate}")
        reserved = ({spec["support_plate"]} if task == "B"
                    else {spec["retention_plate"], *spec["feedback_plates"]})
        pairs = []
        for group in spec["groups"]:
            fit, line = group["fit_plate"], group["cell_line"]
            if (fit not in frozen["folds"][plate]["train_plates"] or fit in reserved or
                    any(well["full_quality_cells_by_cell_line"].get(line, 0) < CELLS // 2 for well in vehicles[fit])):
                raise ValueError(f"Expected matched vehicle data on a fit plate for {plate}")
            pairs.append([(well["sample"], line) for well in vehicles[fit]])
        previous = {cell for row in spec["selected_cells"] for cell in row["cells"]}
        path = output / "folds" / plate
        receipt = path / "fit-vehicles.json"
        expected = {"reference_fold_spec_sha256": evidence["frozen_run_spec_sha256"], "fold": plate,
                    "samples": [[list(pair) for pair in group] for group in pairs]}
        if receipt.is_file():
            recorded = read(receipt)
            if (any(recorded[key] != value for key, value in expected.items()) or
                    recorded["fit_vehicles_sha256"] != file_digest(path / "fit-vehicles.npz") or
                    previous.intersection(recorded["cells"])):
                raise ValueError(f"Saved Tahoe State fit vehicle inputs differ on {plate}")
            receipts[plate] = file_digest(receipt)
        else:
            pending[plate] = (path, expected, pairs, spec["genes"], previous)

    if pending:
        root, shards = expression_release(payload, frozen)
        required = {key: CELLS // 2 for _, _, pairs, _, _ in pending.values() for group in pairs for key in group}
        selected = select_cells(root, shards, required)
        vocabulary = set(pq.read_table(root / "metadata/gene_metadata.parquet", columns=["token_id"])[0].to_pylist())
        expression = read_expression(root, selected, vocabulary)
        for plate, (path, expected, pairs, genes, previous) in pending.items():
            cells = {key: selected[key] for group in pairs for key in group}
            identities = sorted(row[1] for rows in cells.values() for row in rows)
            if previous.intersection(identities):
                raise ValueError(f"Tahoe State fit vehicle cells overlap Task {task} inputs on {plate}")
            profiles = project_cohorts(genes, cells, expression)
            inputs = np.stack([np.concatenate([profiles[key] for key in group]) for group in pairs])
            path.mkdir(parents=True, exist_ok=True)
            stage = path / "fit-vehicles.tmp.npz"
            np.savez_compressed(stage, vehicle=inputs)
            stage.replace(path / "fit-vehicles.npz")
            receipt = path / "fit-vehicles.json"
            atomic_json(receipt, {**expected, "cells": identities, "fit_vehicles_sha256": file_digest(path / "fit-vehicles.npz")})
            receipts[plate] = file_digest(receipt)
            print(f"Prepared matched fit vehicle groups for {plate}", flush=True)

    atomic_json(output / "input-spec.json", {"source": "O09", "task": task, "method": "B13",
                "frozen_membership_sha256": digest, "reference_receipt_sha256": file_digest(reference / "verification.json"),
                "folds": receipts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("B", "C"), default="B")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.payload.resolve(), args.reference.resolve(), args.output.resolve(), args.task)


if __name__ == "__main__":
    main()
