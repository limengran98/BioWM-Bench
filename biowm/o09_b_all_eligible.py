"""Fit and replay the pinned Tahoe B models on all eligible groups per query plate."""

import argparse
import fcntl
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from . import o09_b13 as state
from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .o02_benchmark import SEED, file_sha256
from .o09_b_reference import ALL_ELIGIBLE_VARIANT, verify_batch


VARIANT = "controlled_all_eligible_plate_v1"


def backend(method, reference, root, state_inputs):
    if method == "B13":
        contract, proof = state.checked_inputs(reference, root)
        load = partial(state.checked_fold, reference, root, contract=contract, proof=proof)
        return state, proof, load
    from . import o09_b11 as cpa

    contract, fit, proof = cpa.evidence(reference, state_inputs, root)
    load = partial(cpa.load_fold, reference, state_inputs, root, spec=contract, inputs=fit, proof=proof)
    return cpa, proof, load


def score_state(arrays, device, seed):
    spec, archive_path, vehicle_path = arrays
    with np.load(archive_path, allow_pickle=False) as archive, np.load(vehicle_path, allow_pickle=False) as controls:
        model, result = state.score_fold(spec, archive, controls["vehicle"], device, seed)
    return {key: tensor.cpu() for key, tensor in model.state_dict().items()}, result


def score_cpa(cpa, native, keys, arrays, device, seed):
    spec, archive_path, vehicle_path, validation, validation_path = arrays
    with (np.load(archive_path, allow_pickle=False) as archive, np.load(vehicle_path, allow_pickle=False) as fit,
          np.load(validation_path, allow_pickle=False) as measured):
        targets, controls = measured["treated"], measured["vehicle"]
        values, observations, groups, validation_groups = cpa.prepare_training(spec, validation, archive, fit["vehicle"], targets, controls)
        torch.manual_seed(seed)
        predict, weights = cpa.fit_native(native, keys, values, observations, [str(gene) for gene in spec["genes"]],
                                          seed, control=cpa.CONTROL, constituents=1, device=device.type)
        result = cpa.score(spec, archive, targets, controls, predict, groups, validation_groups, device)
    return {**weights, "state_dict": {key: tensor.detach().cpu() for key, tensor in weights["state_dict"].items()}}, {
        **result, "validation_plate": validation["validation_plate"]}


def fit_recipe(method, runner):
    if method == "B13":
        return {"revision": runner.STATE_REVISION, "training_steps": runner.STEPS, "batch_size": runner.BATCH,
                "cell_set": runner.CELL_SET, "learning_rate": runner.LEARNING_RATE, "weight_decay": runner.WEIGHT_DECAY}
    return {"revision": runner.REVISION, "fit": runner.FIT, "validation": "Independently measured validation plate"}


def phase(reference, root, method, state_inputs, source, lane):
    runner, proof, load_fold = backend(method, reference, root, state_inputs)
    if proof["variant"] != ALL_ELIGIBLE_VARIANT:
        raise ValueError("Tahoe model phase requires the verified all-eligible reference")
    device, lock = runner.runtime()
    score = score_state if method == "B13" else partial(score_cpa, runner, *runner.upstream(source))
    spec = {"source": "O09", "task": "B", "method": method, "variant": VARIANT,
            "input_spec_sha256": file_sha256(root / "input-spec.json"),
            "reference_sha256": file_sha256(reference / "verification.json"),
            "model_runner_sha256": file_sha256(Path(runner.__file__)), "source_sha256": file_sha256(Path(__file__)),
            "seed": SEED, "recipe": fit_recipe(method, runner), "budgets": [0, 1]}
    output = root / lane
    output.mkdir(exist_ok=True)
    write_json(output / "fit-spec.json", spec, freeze=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    results = {}
    for plate in sorted(proof["folds"], key=lambda name: int(name.removeprefix("plate"))):
        arrays = load_fold(plate)
        checkpoint, metrics = output / f"{plate}.pt", output / f"{plate}.metrics.json"
        if not (checkpoint.is_file() and metrics.is_file()):
            weights, result = score(arrays, device, SEED + int(plate.removeprefix("plate")))
            pending = checkpoint.with_suffix(".pt.tmp")
            torch.save(weights, pending)
            pending.replace(checkpoint)
            write_json(metrics, result, freeze=True)
        results[plate] = read_document(metrics)["budget_auc"]
        print(f"Tahoe all eligible {method} {lane} {plate}: H100 budget AUC {results[plate]:.6f}", flush=True)
    write_json(output / "summary.json", {**{key: spec[key] for key in ("source", "task", "method", "variant", "input_spec_sha256")},
               "folds": results}, freeze=True)


def verify(reference, parent, membership, root, method, state_inputs):
    verify_batch(reference, membership, variant=ALL_ELIGIBLE_VARIANT, parent=parent)
    runner, proof, load_fold = backend(method, reference, root, state_inputs)
    first, replay = root / "primary", root / "replay"
    for name in ("fit-spec.json", "runtime-lock.json", "summary.json"):
        if (first / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Tahoe {method} independent replay differs in {name}")
    summary, lock, plan = (read_document(first / name) for name in ("summary.json", "runtime-lock.json", "fit-spec.json"))
    if ((summary["source"], summary["task"], summary["method"], summary["variant"]) != ("O09", "B", method, VARIANT)
            or set(summary["folds"]) != set(proof["folds"]) or lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"]
            or summary["input_spec_sha256"] != plan["input_spec_sha256"] or plan["input_spec_sha256"] != file_sha256(root / "input-spec.json")
            or plan["reference_sha256"] != file_sha256(reference / "verification.json")
            or plan["model_runner_sha256"] != file_sha256(Path(runner.__file__)) or plan["source_sha256"] != file_sha256(Path(__file__))):
        raise ValueError(f"Tahoe {method} scores are outside the verified H100 protocol")
    results = {}
    for plate, auc in summary["folds"].items():
        spec = load_fold(plate)[0]
        name = f"{plate}.metrics.json"
        measured = read_document(first / name)
        groups = len(spec["groups"])
        if ((first / name).read_bytes() != (replay / name).read_bytes()
                or not equal_checkpoint(first / f"{plate}.pt", replay / f"{plate}.pt") or measured["budget_auc"] != auc
                or tuple(point["budget"] for point in measured["points"]) != (0, 1)
                or any(len(point["group_scores"]) != groups for point in measured["points"])):
            raise ValueError(f"Tahoe {method} output disagrees with its complete replay on {plate}")
        results[plate] = {"groups": groups, method: auc,
                          **{label: row["budget_auc"] for label, row in proof["folds"][plate]["scores"].items()}}
    methods = method, "matched_training_mean", "matched_vehicle"
    write_json(root / "verification.json", {**summary, "status": "h100_replays_verified", "folds": results,
               "runtime": lock["cuda"]["device_name"], "query_groups": sum(row["groups"] for row in results.values()),
               "plate_macro_budget_auc": {name: mean(row[name] for row in results.values()) for name in methods},
               "plates_where_model_beats_vehicle": sum(row[method] < row["matched_vehicle"] for row in results.values())}, freeze=True)
    print(f"Tahoe all eligible {method} verified on {len(results)} independent query plates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("B11", "B13"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--parent-reference", type=Path, required=True)
    parser.add_argument("--frozen-membership", type=Path, required=True)
    parser.add_argument("--state-inputs", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--phase", choices=("primary", "replay", "verify"), required=True)
    args = parser.parse_args()
    if args.method == "B11" and (args.state_inputs is None or args.source is None):
        parser.error("CPA requires its upstream source and prepared State fit vehicle inputs")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".phase.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            verify(args.reference, args.parent_reference, args.frozen_membership, args.root, args.method, args.state_inputs)
        else:
            phase(args.reference, args.root, args.method, args.state_inputs, args.source, args.phase)


if __name__ == "__main__":
    main()
