"""Run native CPA on the frozen Tahoe C feedback and retention folds."""

import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .o02_benchmark import SEED, file_sha256
from .o03_b_h100 import energy
from .o08_cpa import FIT, REVISION, fit_native, upstream
from .o09_b11 import CONTROL, prepare_training
from .o09_c13 import checked_fold, checked_inputs
from .o09_feedback import BUDGETS, POLICIES, VARIANT, curves
from .population_cpa import runtime


METHOD = "B11"


def evidence(reference, state, root, membership):
    inputs, proof, frozen = checked_inputs(reference, state, membership)
    spec = read_document(root / "input-spec.json")
    if ((spec["source"], spec["task"], spec["method"]) != ("O09", "C", METHOD) or
            spec["reference_receipt_sha256"] != inputs["reference_receipt_sha256"] or
            spec["frozen_membership_sha256"] != inputs["frozen_membership_sha256"] or
            spec["fit_input_spec_sha256"] != file_sha256(state / "input-spec.json") or
            set(spec["folds"]) != set(inputs["folds"])):
        raise ValueError("Tahoe C CPA validation must match the verified State fit controls and frozen folds")
    return spec, inputs, proof, frozen


def load_fold(reference, state, root, plate, contract):
    spec, inputs, proof, frozen = contract
    setup, archive, fit_controls = checked_fold(reference, state, plate, inputs, proof, frozen)
    directory = root / "folds" / plate
    receipt, matrix = directory / "validation.json", directory / "validation.npz"
    validation = read_document(receipt)
    withheld = {plate, setup["retention_plate"], *setup["feedback_plates"], *(g["fit_plate"] for g in setup["groups"])}
    indices = [row["index"] for row in validation["validation_groups"]]
    fit = read_document(state / "folds" / plate / "fit-vehicles.json")
    used = {cell for row in setup["selected_cells"] for cell in row["cells"]} | set(fit["cells"])
    if (validation["fold"] != plate or validation["validation_plate"] in withheld or
            validation["validation_plate"] not in frozen["folds"][plate]["train_plates"] or
            validation["reference_fold_spec_sha256"] != proof["folds"][plate]["frozen_run_spec_sha256"] or
            validation["fit_vehicles_receipt_sha256"] != inputs["folds"][plate] or
            file_sha256(receipt) != spec["folds"][plate] or file_sha256(matrix) != validation["matrix_sha256"] or
            sorted(indices) != list(range(len(setup["groups"]))) or used.intersection(validation["cells"])):
        raise ValueError(f"Tahoe C CPA validation is not independent or complete on {plate}")
    return setup, archive, fit_controls, validation, matrix


def score_fold(setup, arrays, controls, validation, measured, cpa, keys, device, seed):
    targets, vehicles = measured["treated"], measured["vehicle"]
    data, observations, codes, validation_codes = prepare_training(setup, validation, arrays, controls, targets, vehicles)
    torch.manual_seed(seed)
    predict, weights = fit_native(cpa, keys, data, observations, [str(gene) for gene in setup["genes"]], seed,
                                  control=CONTROL, constituents=1, device=device.type)
    cells, width = setup["cells_per_treatment"], len(setup["genes"])

    def forecasts(visible, conditions):
        if visible.shape != (len(conditions), cells, width) or not np.isfinite(visible).all():
            raise ValueError("Tahoe C CPA input differs from the frozen evaluation shapes")
        result = predict({"controls": visible.reshape(-1, width), "conditions": np.repeat(conditions, cells)})
        return torch.as_tensor(result.reshape(visible.shape), dtype=torch.float64, device=device)

    pairs = defaultdict(list)
    for role in ("query", "feedback_1", "feedback_2", "retention"):
        indices = [i for i, group in enumerate(setup["groups"]) if role in group["measured"]]
        visible = np.stack([arrays[f"{i}_{role}_controls"] for i in indices])
        truth = np.stack([arrays[f"{i}_{role}"] for i in indices])
        fitted = forecasts(visible, codes[indices])
        if truth.shape != fitted.shape or not np.isfinite(truth).all():
            raise ValueError(f"Invalid Tahoe C CPA truth for {role}")
        pairs[role] = list(zip(torch.as_tensor(truth, dtype=torch.float64, device=device), fitted, strict=True))
    metric = curves(pairs, device, width)
    validated = forecasts(vehicles, validation_codes)
    validation_energy = mean(energy(y, p) for y, p in zip(
        torch.as_tensor(targets, dtype=torch.float64, device=device), validated, strict=True))
    weights["state_dict"] = {name: value.detach().cpu() for name, value in weights["state_dict"].items()}
    return {"scores": metric, "validation_plate": validation["validation_plate"],
            "validation_groups": len(validation_codes), "validation_energy": validation_energy}, weights


def run(reference, state, root, membership, source, lane):
    contract = evidence(reference, state, root, membership)
    device, lock = runtime()
    cpa, keys = upstream(source)
    output = root / lane
    output.mkdir(parents=True, exist_ok=True)
    files = (Path(__file__), *(Path(__file__).with_name(f"o09_{name}.py") for name in ("b11", "c13", "feedback")))
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {
        "source": "O09", "task": "C", "variant": VARIANT, "method": METHOD,
        "input_spec_sha256": file_sha256(root / "input-spec.json"), "source_code_sha256": {
            path.name: file_sha256(path) for path in files},
        "native_revision": REVISION, "fit": FIT, "seed_plus_plate": SEED, "budgets": BUDGETS, "policies": POLICIES,
        "validation": "Separate training-member plate with the same frozen treatment and cell-line groups",
    }, freeze=True)
    folds = {}
    for plate in contract[0]["folds"]:
        setup, archive, controls, validation, observed = load_fold(reference, state, root, plate, contract)
        metric, weight = output / f"{plate}.metrics.json", output / f"{plate}.pt"
        if not (metric.is_file() and weight.is_file()):
            with (np.load(archive, allow_pickle=False) as a, np.load(controls, allow_pickle=False) as c,
                  np.load(observed, allow_pickle=False) as m):
                scores, weights = score_fold(setup, a, c["vehicle"], validation, m, cpa, keys, device,
                                             SEED + int(plate.removeprefix("plate")))
            tmp = weight.with_suffix(".pt.tmp")
            torch.save(weights, tmp)
            tmp.replace(weight)
            write_json(metric, scores, freeze=True)
        folds[plate] = {policy: row["query_budget_auc"] for policy, row in read_document(metric)["scores"].items()}
        print(f"Tahoe C CPA {lane} {plate} H100 {folds[plate]}", flush=True)
    write_json(output / "summary.json", {"source": "O09", "task": "C", "variant": VARIANT, "method": METHOD,
                                         "folds": folds}, freeze=True)


def verify(reference, state, root, membership):
    contract = evidence(reference, state, root, membership)
    primary, replay = root / "primary", root / "replay"
    for name in ("runtime-lock.json", "fit-spec.json", "summary.json"):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Tahoe C CPA independent replay differs in {name}")
    lock = read_document(primary / "runtime-lock.json")
    spec = read_document(primary / "fit-spec.json")
    summary = read_document(primary / "summary.json")
    if (lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"] or
            spec["input_spec_sha256"] != file_sha256(root / "input-spec.json") or
            set(summary["folds"]) != set(contract[0]["folds"])):
        raise ValueError("Tahoe C CPA evidence must cover the frozen H100 folds")
    results = {}
    for plate, auc in summary["folds"].items():
        _, _, _, validation, _ = load_fold(reference, state, root, plate, contract)
        metric, weight = f"{plate}.metrics.json", f"{plate}.pt"
        if ((primary / metric).read_bytes() != (replay / metric).read_bytes()
                or not equal_checkpoint(primary / weight, replay / weight)):
            raise ValueError(f"Tahoe C CPA independent scores or weights differ on {plate}")
        row = read_document(primary / metric)
        policies = row["scores"]
        if (auc != {key: item["query_budget_auc"] for key, item in policies.items()} or
                row["validation_plate"] != validation["validation_plate"] or
                row["validation_groups"] != len(validation["validation_groups"])):
            raise ValueError(f"Tahoe C CPA summary differs on {plate}")
        results[plate] = {"query_budget_auc": auc, "validation_plate": row["validation_plate"],
                          "validation_groups": row["validation_groups"], "validation_energy": row["validation_energy"],
                          "retention_energy_change": policies["cumulative_residual"]["points"][-1]["retention_energy"]
                          - policies["frozen"]["points"][-1]["retention_energy"]}
    gains = [row["query_budget_auc"]["frozen"] - row["query_budget_auc"]["cumulative_residual"]
             for row in results.values()]
    write_json(root / "verification.json", {**summary, "status": "h100_cpa_task_c_replays_verified",
               "frozen_membership_sha256": contract[0]["frozen_membership_sha256"], "folds": results,
               "query_budget_auc": {p: mean(row["query_budget_auc"][p] for row in results.values()) for p in POLICIES},
               "query_budget_auc_gain": mean(gains), "query_budget_auc_gain_fold_sample_sd": stdev(gains),
               "folds_improved": sum(gain > 0 for gain in gains),
               "retention_energy_change": mean(row["retention_energy_change"] for row in results.values())}, freeze=True)
    print(f"Verified Tahoe C CPA on all {len(results)} frozen H100 folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "state-inputs", "source", "frozen-membership"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--phase", choices=("primary", "replay", "verify"), required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        shared = (args.reference, args.state_inputs, args.root, args.frozen_membership)
        if args.phase == "verify":
            verify(*shared)
        else:
            run(*shared, args.source, args.phase)


if __name__ == "__main__":
    main()
