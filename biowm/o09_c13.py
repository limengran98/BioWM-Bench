"""Run State with the frozen Tahoe C feedback and retention protocol."""

import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .o02_benchmark import SEED, file_sha256
from .o08_state import transform
from .o09_b13 import fit_state
from .o09_feedback import BUDGETS, POLICIES, VARIANT, check_partition, curves
from .population_state import BATCH, CELL_SET, LEARNING_RATE, STEPS, WEIGHT_DECAY, runtime


METHOD = "B13"


def checked_inputs(reference, root, membership):
    contract = read_document(root / "input-spec.json")
    proof_file = reference / "verification.json"
    proof = read_document(proof_file)
    frozen = read_document(membership)
    digest = file_sha256(membership)
    if ((contract["source"], contract["task"], contract["method"]) != ("O09", "C", METHOD) or
            proof["status"] != "h100_plate_feedback_replays_verified" or
            contract["reference_receipt_sha256"] != file_sha256(proof_file) or
            contract["frozen_membership_sha256"] != digest or proof["frozen_membership_sha256"] != digest or
            set(contract["folds"]) != set(frozen["folds"]) or set(proof["folds"]) != set(frozen["folds"])):
        raise ValueError("Tahoe State C controls must match all replay-verified Task C plates")
    return contract, proof, frozen


def checked_fold(reference, root, plate, contract, proof, frozen):
    base = reference / "folds" / plate / "inputs"
    spec_file, arrays = base / "run-spec.json", base / "inputs.npz"
    fit_dir = root / "folds" / plate
    controls, receipt = fit_dir / "fit-vehicles.npz", fit_dir / "fit-vehicles.json"
    spec, fit = read_document(spec_file), read_document(receipt)
    spec_hash = file_sha256(spec_file)
    check_partition(spec)
    training = set(frozen["folds"][plate]["train_plates"])
    roles = {spec["retention_plate"], *spec["feedback_plates"], *(g["fit_plate"] for g in spec["groups"])}
    if ((spec["source"], spec["task"], spec["variant"], spec["query_plate"]) != ("O09", "C", VARIANT, plate) or
            tuple(spec["budgets"]) != BUDGETS or spec["cells_per_treatment"] != CELL_SET or not roles <= training or
            spec_hash != proof["folds"][plate]["frozen_run_spec_sha256"] or
            spec_hash != fit["reference_fold_spec_sha256"] or fit["fold"] != plate or
            file_sha256(arrays) != spec["input_sha256"] or file_sha256(receipt) != contract["folds"][plate] or
            file_sha256(controls) != fit["fit_vehicles_sha256"] or
            {cell for row in spec["selected_cells"] for cell in row["cells"]}.intersection(fit["cells"])):
        raise ValueError(f"Tahoe State C fold {plate} differs from the frozen input")
    return spec, arrays, controls


def score_fold(spec, arrays, controls, device, seed):
    groups = spec["groups"]
    labels = [json.dumps(group["condition"], sort_keys=True) for group in groups]
    vocabulary = {label: index for index, label in enumerate(sorted(set(labels)))}
    codes = torch.tensor([vocabulary[label] for label in labels], device=device)
    shape = len(groups), CELL_SET, len(spec["genes"])
    treated = np.stack([arrays[f"{i}_fit"] for i in range(len(groups))])
    if any(a.shape != shape or not np.isfinite(a).all() for a in (controls, treated)):
        raise ValueError("Invalid Tahoe State training matrices")
    model, codes, losses = fit_state(torch.as_tensor(controls, dtype=torch.float32, device=device),
                                    torch.as_tensor(treated, dtype=torch.float32, device=device),
                                    codes, len(vocabulary), device, seed)
    pairs = defaultdict(list)
    with torch.inference_mode():
        for role in ("query", "feedback_1", "feedback_2", "retention"):
            indices = [i for i, group in enumerate(groups) if role in group["measured"]]
            truth = np.stack([arrays[f"{i}_{role}"] for i in indices])
            visible = np.stack([arrays[f"{i}_{role}_controls"] for i in indices])
            expected = len(indices), *shape[1:]
            if any(a.shape != expected or not np.isfinite(a).all() for a in (truth, visible)):
                raise ValueError(f"Invalid Tahoe State evaluation matrices for {role}")
            predictions = transform(model, torch.as_tensor(visible, dtype=torch.float32, device=device), codes[indices])
            if predictions.shape != expected or not torch.isfinite(predictions).all():
                raise ValueError(f"Invalid Tahoe State forecasts for {role}")
            truth = torch.as_tensor(truth, dtype=torch.float64, device=device)
            pairs[role] = list(zip(truth, predictions.double(), strict=True))
    scores = curves(pairs, device, shape[-1])
    return model, {"training_losses": losses, "conditions": len(vocabulary), "scores": scores}


def run(reference, root, membership, lane):
    contract, proof, frozen = checked_inputs(reference, root, membership)
    device, lock = runtime()
    output = root / lane
    output.mkdir(parents=True, exist_ok=True)
    files = (Path(__file__), Path(__file__).with_name("o09_b13.py"), Path(__file__).with_name("o09_feedback.py"))
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"task": "C", "method": METHOD, "variant": VARIANT,
               "input_spec_sha256": file_sha256(root / "input-spec.json"),
               "source_code_sha256": {path.name: file_sha256(path) for path in files},
               "training": {"steps": STEPS, "batch_size": BATCH, "cell_set": CELL_SET, "learning_rate": LEARNING_RATE,
                            "weight_decay": WEIGHT_DECAY, "seed_plus_plate": SEED},
               "budgets": BUDGETS, "policies": POLICIES}, freeze=True)
    folds = {}
    for plate in contract["folds"]:
        spec, arrays, controls = checked_fold(reference, root, plate, contract, proof, frozen)
        metrics, checkpoint = output / f"{plate}.metrics.json", output / f"{plate}.pt"
        if not (metrics.is_file() and checkpoint.is_file()):
            with np.load(arrays, allow_pickle=False) as a, np.load(controls, allow_pickle=False) as c:
                model, scores = score_fold(spec, a, c["vehicle"], device, SEED + int(plate.removeprefix("plate")))
            tmp = checkpoint.with_suffix(".pt.tmp")
            torch.save(model.cpu().state_dict(), tmp)
            tmp.replace(checkpoint)
            write_json(metrics, scores, freeze=True)
        folds[plate] = {policy: value["query_budget_auc"] for policy, value in read_document(metrics)["scores"].items()}
        print(f"Tahoe C State {lane} {plate} H100 {folds[plate]}", flush=True)
    write_json(output / "summary.json", {"source": "O09", "task": "C", "method": METHOD, "variant": VARIANT,
                                         "folds": folds}, freeze=True)


def verify(reference, root, membership):
    contract, proof, frozen = checked_inputs(reference, root, membership)
    primary, replay = root / "primary", root / "replay"
    for name in ("runtime-lock.json", "fit-spec.json", "summary.json"):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Tahoe C State independent replay differs in {name}")
    runtime_lock = read_document(primary / "runtime-lock.json")
    summary = read_document(primary / "summary.json")
    fit_spec = read_document(primary / "fit-spec.json")
    if (runtime_lock["device"] != "cuda" or "H100" not in runtime_lock["cuda"]["device_name"] or
            fit_spec["input_spec_sha256"] != file_sha256(root / "input-spec.json") or
            set(summary["folds"]) != set(contract["folds"])):
        raise ValueError("Tahoe C State evidence must cover all frozen H100 folds")
    result = {}
    for plate, scores in summary["folds"].items():
        checked_fold(reference, root, plate, contract, proof, frozen)
        metric, checkpoint = f"{plate}.metrics.json", f"{plate}.pt"
        if ((primary / metric).read_bytes() != (replay / metric).read_bytes() or
                not equal_checkpoint(primary / checkpoint, replay / checkpoint)):
            raise ValueError(f"Tahoe C State independent scoring or weights differ on {plate}")
        curves_by_policy = read_document(primary / metric)["scores"]
        if scores != {name: row["query_budget_auc"] for name, row in curves_by_policy.items()}:
            raise ValueError(f"Tahoe C State summary differs on {plate}")
        result[plate] = {"query_budget_auc": scores,
                         "retention_energy_change": curves_by_policy["cumulative_residual"]["points"][-1]["retention_energy"]
                         - curves_by_policy["frozen"]["points"][-1]["retention_energy"]}
    write_json(root / "verification.json", {**summary, "status": "h100_state_task_c_replays_verified",
               "frozen_membership_sha256": contract["frozen_membership_sha256"], "folds": result,
               "query_budget_auc": {p: mean(row["query_budget_auc"][p] for row in result.values()) for p in POLICIES},
               "folds_improved": sum(row["query_budget_auc"]["cumulative_residual"] < row["query_budget_auc"]["frozen"]
                                     for row in result.values()),
               "retention_energy_change": mean(row["retention_energy_change"] for row in result.values())}, freeze=True)
    print(f"Verified Tahoe C State on all {len(result)} frozen H100 folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--frozen-membership", type=Path, required=True)
    parser.add_argument("--phase", choices=("primary", "replay", "verify"), required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            verify(args.reference, args.root, args.frozen_membership)
        else:
            run(args.reference, args.root, args.frozen_membership, args.phase)


if __name__ == "__main__":
    main()
