"""Freeze an independent CPA validation plate for each Tahoe query plate."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from acquire_share import atomic_json
from audit_tahoe_metadata import read
from prepare_tahoe_b_pilot import (
    CELLS, expression_release, load_membership, plate_groups, project_cohorts, read_expression, select_cells,
)
from prepare_tahoe_state import file_digest


def validation_geometry(spec, training_plates, eligible, vehicles):
    held_roles = {spec["support_plate"]} if spec["task"] == "B" else {spec["retention_plate"], *spec["feedback_plates"]}
    candidates = set(training_plates) - held_roles - {group["fit_plate"] for group in spec["groups"]}
    if not candidates:
        raise ValueError("Tahoe CPA requires an independent validation plate")
    keys = [(tuple(tuple(entry) for entry in group["condition"]), group["cell_line"]) for group in spec["groups"]]
    chosen = min(candidates, key=lambda plate: (-sum(key in eligible[plate] for key in keys), int(plate.removeprefix("plate"))))
    groups = [{"index": i, "cell_line": key[1], "treated": eligible[chosen][key],
               "vehicles": [well["sample"] for well in vehicles[chosen]]}
              for i, key in enumerate(keys) if key in eligible[chosen]]
    if not groups:
        raise ValueError("Independent Tahoe CPA validation lacks measured groups")
    return chosen, groups


def required_counts(groups):
    counts = {}
    for group in groups:
        line = group["cell_line"]
        counts[group["treated"], line] = CELLS
        for well in group["vehicles"]:
            counts[well, line] = CELLS // 2
    return counts


def prepare(payload, reference, state, output, task="B"):
    frozen, digest, membership = load_membership(payload)
    proof_path = reference / "verification.json"
    proof = read(proof_path)
    state_path = state / "input-spec.json"
    fit = read(state_path)
    status = {"B": "h100_plate_replays_verified", "C": "h100_plate_feedback_replays_verified"}[task]
    if (proof.get("task") != task or proof["status"] != status or proof["frozen_membership_sha256"] != digest or
            (fit["task"], fit["method"]) != (task, "B13") or fit["reference_receipt_sha256"] != file_digest(proof_path) or
            set(proof["folds"]) != set(fit["folds"]) or set(proof["folds"]) != set(frozen["folds"])):
        raise ValueError(f"Tahoe CPA requires the frozen Task {task} inputs and linked fit-plate vehicles")
    eligible, vehicles = plate_groups(membership)
    pending, receipts = {}, {}
    for plate, evidence in proof["folds"].items():
        inputs = reference / "folds" / plate / "inputs"
        spec_path = inputs / "run-spec.json"
        spec = read(spec_path)
        vehicle_receipt = state / "folds" / plate / "fit-vehicles.json"
        recorded_vehicles = read(vehicle_receipt)
        if ((spec["task"], spec["query_plate"]) != (task, plate) or
                file_digest(spec_path) != evidence["frozen_run_spec_sha256"] or
                file_digest(vehicle_receipt) != fit["folds"][plate] or
                recorded_vehicles["reference_fold_spec_sha256"] != evidence["frozen_run_spec_sha256"]):
            raise ValueError(f"Tahoe CPA input binding differs on {plate}")
        validation, groups = validation_geometry(spec, frozen["folds"][plate]["train_plates"], eligible, vehicles)
        previous = {cell for row in spec["selected_cells"] for cell in row["cells"]} | set(recorded_vehicles["cells"])
        expected = {"fold": plate, "validation_plate": validation, "validation_groups": groups,
                    "reference_fold_spec_sha256": evidence["frozen_run_spec_sha256"],
                    "fit_vehicles_receipt_sha256": fit["folds"][plate]}
        path = output / "folds" / plate
        receipt = path / "validation.json"
        if receipt.is_file():
            recorded = read(receipt)
            if (any(recorded[key] != value for key, value in expected.items()) or
                    recorded["matrix_sha256"] != file_digest(path / "validation.npz") or previous.intersection(recorded["cells"])):
                raise ValueError(f"Saved Tahoe CPA validation differs on {plate}")
            receipts[plate] = file_digest(receipt)
        else:
            pending[plate] = (path, expected, spec["genes"], previous)

    if pending:
        root, shards = expression_release(payload, frozen)
        required = {}
        for _, detail, _, _ in pending.values():
            for group, count in required_counts(detail["validation_groups"]).items():
                if required.setdefault(group, count) != count:
                    raise ValueError("Conflicting Tahoe CPA validation sample sizes")
        selected = select_cells(root, shards, required)
        vocabulary = set(pq.read_table(root / "metadata/gene_metadata.parquet", columns=["token_id"])[0].to_pylist())
        expression = read_expression(root, selected, vocabulary)
        for plate, (path, detail, genes, previous) in pending.items():
            groups = detail["validation_groups"]
            cells = {key: selected[key] for key in required_counts(groups)}
            identities = sorted(row[1] for rows in cells.values() for row in rows)
            if previous.intersection(identities):
                raise ValueError(f"Tahoe CPA validation cells overlap another split on {plate}")
            profiles = project_cohorts(genes, cells, expression)
            treated = [profiles[group["treated"], group["cell_line"]] for group in groups]
            controls = [np.concatenate([profiles[well, group["cell_line"]] for well in group["vehicles"]]) for group in groups]
            path.mkdir(parents=True, exist_ok=True)
            stage = path / "validation.tmp.npz"
            np.savez_compressed(stage, treated=np.stack(treated), vehicle=np.stack(controls))
            stage.replace(path / "validation.npz")
            receipt = path / "validation.json"
            atomic_json(receipt, {**detail, "cells": identities, "matrix_sha256": file_digest(path / "validation.npz")})
            receipts[plate] = file_digest(receipt)
            print(f"Prepared independent CPA validation for {plate} on {detail['validation_plate']}: {len(groups)} groups", flush=True)

    atomic_json(output / "input-spec.json", {"source": "O09", "task": task, "method": "B11",
                "frozen_membership_sha256": digest, "reference_receipt_sha256": file_digest(proof_path),
                "fit_input_spec_sha256": file_digest(state_path), "folds": receipts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--state-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("B", "C"), default="B")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.payload.resolve(), args.reference.resolve(), args.state_inputs.resolve(), args.output.resolve(), args.task)


if __name__ == "__main__":
    main()
