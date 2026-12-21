"""Score the pinned CPA model on the same controlled Tahoe B plates as State."""

import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import torch

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .metrics import budget_auc
from .o02_benchmark import SEED, file_sha256
from .o03_b_h100 import energy
from .o08_cpa import FIT, REVISION, fit_native, upstream
from .o09_b13 import checked_fold, checked_inputs
from .o09_b_reference import verify_batch as verify_reference
from .population_cpa import runtime


VARIANT = "controlled_cpa_known_plate_v1"
CONTROL = "vehicle"


def evidence(reference, state, root):
    inputs, proof = checked_inputs(reference, state)
    spec = read_document(root / "input-spec.json")
    if ((spec["source"], spec["task"], spec["method"]) != ("O09", "B", "B11") or
            spec["reference_receipt_sha256"] != inputs["reference_receipt_sha256"] or
            spec["frozen_membership_sha256"] != inputs["frozen_membership_sha256"] or
            spec["fit_input_spec_sha256"] != file_sha256(state / "input-spec.json") or set(spec["folds"]) != set(inputs["folds"])):
        raise ValueError("Tahoe CPA validation receipts do not match the frozen Task B inputs")
    return spec, inputs, proof


def load_fold(reference, state, root, plate, spec, inputs, proof):
    setup, archive, fit_vehicles = checked_fold(reference, state, plate, inputs, proof)
    path = root / "folds" / plate
    receipt_path = path / "validation.json"
    validation = read_document(receipt_path)
    matrix = path / "validation.npz"
    reserved = {plate, setup["support_plate"], *(group["fit_plate"] for group in setup["groups"])}
    groups = validation["validation_groups"]
    indices = [row["index"] for row in groups]
    if (validation["fold"] != plate or validation["validation_plate"] in reserved or
            validation["reference_fold_spec_sha256"] != proof["folds"][plate]["frozen_run_spec_sha256"] or
            validation["fit_vehicles_receipt_sha256"] != inputs["folds"][plate] or
            file_sha256(receipt_path) != spec["folds"][plate] or file_sha256(matrix) != validation["matrix_sha256"] or
            not indices or len(set(indices)) != len(indices) or any(i not in range(len(setup["groups"])) for i in indices)):
        raise ValueError(f"Tahoe CPA validation input binding differs for {plate}")
    return setup, archive, fit_vehicles, validation, matrix


def group_matrices(spec, archive, role):
    return np.stack([archive[f"{i}_{role}"] for i in range(len(spec["groups"]))])


def prepare_training(setup, fold, matrices, fit_controls, validation, validation_controls):
    keys = [json.dumps(group["condition"], sort_keys=True) for group in setup["groups"]]
    labels = {key: f"condition_{i}" for i, key in enumerate(sorted(set(keys)))}
    fit_conditions = np.asarray([labels[key] for key in keys])
    validation_conditions = fit_conditions[[row["index"] for row in fold["validation_groups"]]]
    width, size = len(setup["genes"]), setup["cells_per_treatment"]
    values = []
    conditions, partitions = [], []
    for part, treated, control, codes in (("train", group_matrices(setup, matrices, "fit"), fit_controls, fit_conditions),
                                        ("validation", validation, validation_controls, validation_conditions)):
        shape = len(codes), size, width
        if any(array.shape != shape or not np.isfinite(array).all() for array in (treated, control)):
            raise ValueError("Tahoe CPA training or validation has invalid dimensions or values")
        values.extend((treated.reshape(-1, width), control.reshape(-1, width)))
        conditions.extend(np.repeat(codes, size))
        conditions.extend([CONTROL] * (len(codes) * size))
        partitions.extend([part] * (2 * len(codes) * size))
    obs = pd.DataFrame({"condition": conditions, "dose": ["0.0" if label == CONTROL else "1.0" for label in conditions],
                        "split": partitions}, index=[f"cell-{i}" for i in range(len(conditions))])
    return np.concatenate(values), obs, fit_conditions, validation_conditions


def score(setup, arrays, validation, validation_controls, predict, groups, validation_groups, device):
    cells = setup["cells_per_treatment"]

    def forecast(controls, codes):
        estimate = predict({"controls": controls.reshape(-1, controls.shape[-1]), "conditions": np.repeat(codes, cells)})
        return torch.as_tensor(estimate.reshape(controls.shape), dtype=torch.float64, device=device)

    def measured(values):
        return torch.as_tensor(values, dtype=torch.float64, device=device)

    def distances(target, estimate):
        return [energy(truth, forecast) for truth, forecast in zip(target, estimate, strict=True)]

    validation_error = mean(distances(measured(validation), forecast(validation_controls, validation_groups)))
    query = forecast(group_matrices(setup, arrays, "query_controls"), groups)
    support = forecast(group_matrices(setup, arrays, "support_controls"), groups)
    correction = (measured(group_matrices(setup, arrays, "support")) - support).mean(dim=1, keepdim=True)
    truth = measured(group_matrices(setup, arrays, "query"))
    points = []
    for budget, estimates in enumerate((query, query + correction)):
        group_scores = distances(truth, estimates)
        points.append({"budget": budget, "query_macro_energy": mean(group_scores), "group_scores": group_scores})
    return {"points": points, "budget_auc": budget_auc([(p["budget"], p["query_macro_energy"]) for p in points], max_budget=1),
            "validation_energy": validation_error, "validation_groups": len(validation_groups),
            "validation_conditions": len(set(validation_groups)), "fit_conditions": len(set(groups))}


def run(reference, state, source, root, phase):
    spec, inputs, proof = evidence(reference, state, root)
    device, lock = runtime()
    cpa, keys = upstream(source)
    output = root / phase
    output.mkdir(parents=True, exist_ok=True)
    digest = file_sha256(root / "input-spec.json")
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"source": "O09", "task": "B", "method": "B11", "variant": VARIANT,
               "input_spec_sha256": digest, "source_sha256": file_sha256(Path(__file__)),
               "native_source_revision": REVISION, "fit": FIT, "seed": SEED,
               "validation": "independent measured plate, fixed schedule even with partial condition coverage",
               "update": "Mean residual within the same group measured on the support plate."}, freeze=True)
    scores = {}
    for plate in sorted(spec["folds"], key=lambda name: int(name.removeprefix("plate"))):
        setup, archive_path, fit_path, validation, validation_path = load_fold(reference, state, root, plate, spec, inputs, proof)
        metrics, checkpoint = output / f"{plate}.metrics.json", output / f"{plate}.pt"
        if not (metrics.is_file() and checkpoint.is_file()):
            with (np.load(archive_path, allow_pickle=False) as archive, np.load(fit_path, allow_pickle=False) as fit,
                  np.load(validation_path, allow_pickle=False) as measured):
                validation_targets, validation_controls = measured["treated"], measured["vehicle"]
                values, observations, groups, validation_groups = prepare_training(
                    setup, validation, archive, fit["vehicle"], validation_targets, validation_controls)
                seed = SEED + int(plate.removeprefix("plate"))
                torch.manual_seed(seed)
                predict, weights = fit_native(cpa, keys, values, observations, [str(gene) for gene in setup["genes"]],
                                              seed, control=CONTROL, constituents=1, device=device.type)
                result = score(setup, archive, validation_targets, validation_controls, predict, groups, validation_groups, device)
            pending = checkpoint.with_suffix(".pt.tmp")
            torch.save({**weights, "state_dict": {key: value.detach().cpu() for key, value in weights["state_dict"].items()}}, pending)
            pending.replace(checkpoint)
            write_json(metrics, {**result, "validation_plate": validation["validation_plate"]}, freeze=True)
        scores[plate] = read_document(metrics)["budget_auc"]
        print(f"Tahoe B11 {phase} {plate} H100 budget AUC {scores[plate]:.6f}", flush=True)
    write_json(output / "summary.json", {"source": "O09", "task": "B", "method": "B11", "variant": VARIANT,
               "input_spec_sha256": digest, "folds": scores}, freeze=True)


def verify(reference, state, root, membership):
    verify_reference(reference, membership)
    spec, inputs, proof = evidence(reference, state, root)
    primary, replay = root / "primary", root / "replay"
    for name in ("fit-spec.json", "runtime-lock.json", "summary.json"):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Tahoe B11 independent replay differs in {name}")
    summary, lock = read_document(primary / "summary.json"), read_document(primary / "runtime-lock.json")
    if (summary["input_spec_sha256"] != file_sha256(root / "input-spec.json") or set(summary["folds"]) != set(spec["folds"]) or
            lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"]):
        raise ValueError("Tahoe CPA output differs from the frozen H100 task")
    rows = {}
    for plate, auc in summary["folds"].items():
        load_fold(reference, state, root, plate, spec, inputs, proof)
        name = f"{plate}.metrics.json"
        if ((primary / name).read_bytes() != (replay / name).read_bytes() or
                not equal_checkpoint(primary / f"{plate}.pt", replay / f"{plate}.pt")):
            raise ValueError(f"Tahoe B11 replay differs in H100 metrics or weights on {plate}")
        metrics = read_document(primary / name)
        if metrics["budget_auc"] != auc:
            raise ValueError(f"Tahoe B11 summary differs from the fold score on {plate}")
        rows[plate] = {"B11": auc, **{key: value["budget_auc"] for key, value in proof["folds"][plate]["scores"].items()},
                       "B11_budget_0": metrics["points"][0]["query_macro_energy"], "B11_budget_1": metrics["points"][1]["query_macro_energy"],
                       **{key: metrics[key] for key in ("validation_plate", "validation_groups", "validation_conditions", "validation_energy", "fit_conditions")}}
    methods = ("B11", "matched_training_mean", "matched_vehicle")
    write_json(root / "verification.json", {**summary, "status": "h100_cpa_replays_verified",
               "runtime": lock["cuda"]["device_name"], "upstream_revision": REVISION, "folds": rows,
               "plate_macro_budget_auc": {method: mean(row[method] for row in rows.values()) for method in methods},
               "plates_where_cpa_beats_vehicle": sum(row["B11"] < row["matched_vehicle"] for row in rows.values())}, freeze=True)
    print(f"Tahoe B11 verified scores and checkpoints on {len(rows)} H100 query plates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--state-inputs", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--frozen-membership", type=Path, required=True)
    parser.add_argument("--phase", required=True, choices=("primary", "replay", "verify"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            verify(args.reference, args.state_inputs, args.root, args.frozen_membership)
        else:
            run(args.reference, args.state_inputs, args.source, args.root, args.phase)


if __name__ == "__main__":
    main()
