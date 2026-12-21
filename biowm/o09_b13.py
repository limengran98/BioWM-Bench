"""Evaluate the pinned State transition model on the controlled Tahoe B plates."""

import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .metrics import budget_auc
from .o02_benchmark import SEED, file_sha256
from .o03_b_h100 import energy
from .o08_state import transform
from .o09_b_reference import verify_batch as verify_reference
from .o10_benchmark import STATE_REVISION, make_state_model
from .population_state import BATCH, CELL_SET, LEARNING_RATE, STEPS, WEIGHT_DECAY, runtime


VARIANT = "controlled_state_known_plate_v1"


def checked_inputs(reference, root):
    contract = read_document(root / "input-spec.json")
    proof_path = reference / "verification.json"
    proof = read_document(proof_path)
    if ((contract["source"], contract["task"], contract["method"]) != ("O09", "B", "B13") or
            contract["reference_receipt_sha256"] != file_sha256(proof_path) or
            contract["frozen_membership_sha256"] != proof["frozen_membership_sha256"] or
            set(contract["folds"]) != set(proof["folds"])):
        raise ValueError("Tahoe State fit controls do not match the verified Task B plates")
    return contract, proof


def checked_fold(reference, root, plate, contract, proof):
    base = reference / "folds" / plate / "inputs"
    fold = root / "folds" / plate
    spec_path, matrix_path = base / "run-spec.json", base / "inputs.npz"
    spec = read_document(spec_path)
    vehicle_path = fold / "fit-vehicles.npz"
    vehicle_receipt = fold / "fit-vehicles.json"
    fit = read_document(vehicle_receipt)
    spec_hash = file_sha256(spec_path)
    if (spec["query_plate"] != plate or tuple(spec["budgets"]) != (0, 1) or
            spec["cells_per_treatment"] != CELL_SET or len(spec["genes"]) != 128 or
            spec_hash != proof["folds"][plate]["frozen_run_spec_sha256"] or
            spec_hash != fit["reference_fold_spec_sha256"] or file_sha256(matrix_path) != spec["input_sha256"] or
            file_sha256(vehicle_receipt) != contract["folds"][plate] or file_sha256(vehicle_path) != fit["fit_vehicles_sha256"] or
            any(group["fit_plate"] in (plate, spec["support_plate"]) for group in spec["groups"])):
        raise ValueError(f"Tahoe State input bindings differ for {plate}")
    return spec, matrix_path, vehicle_path


def fit_state(controls, targets, indices, n_conditions, device, seed):
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    model = make_state_model(controls.shape[-1], CELL_SET, n_conditions, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    codes = torch.eye(n_conditions, device=device)[indices]
    losses = []
    for _ in range(STEPS):
        groups = torch.randint(len(indices), (BATCH,), generator=generator, device=device)
        predicted = transform(model, controls[groups], codes[groups])
        loss = model._compute_distribution_loss(predicted, targets[groups]).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite Tahoe State training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), codes, losses


def score_fold(spec, matrices, vehicle, device, seed):
    shape = len(spec["groups"]), CELL_SET, len(spec["genes"])
    labels = [json.dumps(group["condition"], sort_keys=True) for group in spec["groups"]]
    vocabulary = {label: i for i, label in enumerate(sorted(set(labels)))}
    indices = torch.tensor([vocabulary[label] for label in labels], device=device)

    def values(array, dtype):
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError("Tahoe State group matrices differ from the frozen task dimensions")
        return torch.as_tensor(array, device=device, dtype=dtype)

    def role(name, dtype):
        return values(np.stack([matrices[f"{i}_{name}"] for i in range(shape[0])]), dtype)

    model, codes, losses = fit_state(values(vehicle, torch.float32), role("fit", torch.float32),
                                     indices, len(vocabulary), device, seed)
    with torch.inference_mode():
        prediction = transform(model, role("query_controls", torch.float32), codes).double()
        support = transform(model, role("support_controls", torch.float32), codes).double()
        correction = (role("support", torch.float64) - support).mean(dim=1, keepdim=True)
        truth = role("query", torch.float64)
        points = []
        for budget, estimates in enumerate((prediction, prediction + correction)):
            scores = [energy(target, estimate) for target, estimate in zip(truth, estimates, strict=True)]
            points.append({"budget": budget, "query_macro_energy": mean(scores), "group_scores": scores})
    return model, {"points": points, "training_loss": losses, "condition_count": len(vocabulary),
                   "budget_auc": budget_auc([(row["budget"], row["query_macro_energy"]) for row in points], max_budget=1)}


def phase(reference, root, name):
    contract, proof = checked_inputs(reference, root)
    device, lock = runtime()
    output = root / name
    output.mkdir(parents=True, exist_ok=True)
    spec_hash = file_sha256(root / "input-spec.json")
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"source": "O09", "task": "B", "method": "B13", "variant": VARIANT,
               "input_spec_sha256": spec_hash, "source_sha256": file_sha256(Path(__file__)),
               "native_source_revision": STATE_REVISION, "training_steps": STEPS, "batch_size": BATCH,
               "cell_set": CELL_SET, "seed": SEED, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
               "update": "Mean residual within the same group measured on the support plate."}, freeze=True)
    scores = {}
    for plate in sorted(contract["folds"], key=lambda name: int(name.removeprefix("plate"))):
        spec, archive_path, vehicle_path = checked_fold(reference, root, plate, contract, proof)
        metrics, weights = output / f"{plate}.metrics.json", output / f"{plate}.pt"
        if not (weights.is_file() and metrics.is_file()):
            with np.load(archive_path, allow_pickle=False) as archive, np.load(vehicle_path, allow_pickle=False) as controls:
                model, result = score_fold(spec, archive, controls["vehicle"], device,
                                           SEED + int(plate.removeprefix("plate")))
            temporary = weights.with_suffix(".pt.tmp")
            torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temporary)
            temporary.replace(weights)
            write_json(metrics, result, freeze=True)
        scores[plate] = read_document(metrics)["budget_auc"]
        print(f"Tahoe B13 {name} {plate} H100 budget AUC {scores[plate]:.6f}", flush=True)
    write_json(output / "summary.json", {"source": "O09", "task": "B", "method": "B13", "variant": VARIANT,
               "input_spec_sha256": spec_hash, "folds": scores}, freeze=True)


def verify(reference, root, membership):
    verify_reference(reference, membership)
    contract, proof = checked_inputs(reference, root)
    primary, replay = root / "primary", root / "replay"
    for name in ("fit-spec.json", "runtime-lock.json", "summary.json"):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Tahoe B13 independent replay differs in {name}")
    summary, lock = read_document(primary / "summary.json"), read_document(primary / "runtime-lock.json")
    if (summary["input_spec_sha256"] != file_sha256(root / "input-spec.json") or
            set(summary["folds"]) != set(contract["folds"]) or lock["device"] != "cuda" or
            "H100" not in lock["cuda"]["device_name"]):
        raise ValueError("Tahoe State primary or replay is not bound to the fixed H100 task")
    rows = {}
    for plate, auc in summary["folds"].items():
        checked_fold(reference, root, plate, contract, proof)
        name = f"{plate}.metrics.json"
        if ((primary / name).read_bytes() != (replay / name).read_bytes() or
                not equal_checkpoint(primary / f"{plate}.pt", replay / f"{plate}.pt")):
            raise ValueError(f"Tahoe B13 replay differs in H100 metrics or weights on {plate}")
        metrics = read_document(primary / name)
        if metrics["budget_auc"] != auc:
            raise ValueError(f"Tahoe B13 summary does not match the fold result on {plate}")
        rows[plate] = {"B13": auc, **{key: value["budget_auc"] for key, value in proof["folds"][plate]["scores"].items()},
                       "B13_budget_0": metrics["points"][0]["query_macro_energy"],
                       "B13_budget_1": metrics["points"][1]["query_macro_energy"], "conditions": metrics["condition_count"]}
    methods = ("B13", "matched_training_mean", "matched_vehicle")
    write_json(root / "verification.json", {**summary, "status": "h100_state_replays_verified",
               "runtime": lock["cuda"]["device_name"], "upstream_revision": STATE_REVISION, "folds": rows,
               "plate_macro_budget_auc": {method: mean(row[method] for row in rows.values()) for method in methods},
               "plates_where_state_beats_vehicle": sum(row["B13"] < row["matched_vehicle"] for row in rows.values())}, freeze=True)
    print(f"Tahoe B13 verified outputs and checkpoints on {len(rows)} H100 query plates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--frozen-membership", type=Path, required=True)
    parser.add_argument("--phase", required=True, choices=("primary", "replay", "verify"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            verify(args.reference, args.root, args.frozen_membership)
        else:
            phase(args.reference, args.root, args.phase)


if __name__ == "__main__":
    main()
