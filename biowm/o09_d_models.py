"""Replay Tahoe D learning with independently replayed Task C model weights."""

import argparse
import fcntl
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .o02_benchmark import file_sha256
from .o09_learning_replay import BUDGETS, ORDERS, VARIANT, read_matrix, schedules, score_order


MODELS = {"B11": ("c11-cpa-fixed-reveal-v1", "h100_cpa_task_c_replays_verified"),
          "B13": ("c13-state-fixed-reveal-v1", "h100_state_task_c_replays_verified")}
LANES = ("primary", "replay")
METHOD_VARIANT = "fixed_measured_replay_models_v1"


def checkpoint_model(method, setup, weights, payload, device):
    size, width = setup["cells_per_treatment"], len(setup["genes"])
    names = [json.dumps(group["condition"], sort_keys=True) for group in setup["groups"]]
    vocabulary = {name: i for i, name in enumerate(sorted(set(names)))}
    indices = [vocabulary[name] for name in names]
    if method == "B13":
        from .o08_state import transform
        from .o10_benchmark import make_state_model

        model = make_state_model(width, size, len(vocabulary), device).eval()
        model.load_state_dict(weights)
        codes = torch.eye(len(vocabulary), device=device)[indices]

        def predict(controls, groups):
            return transform(model, controls.float(), codes[groups])

        return predict

    from .o08_cpa import FIT, REVISION, upstream

    _, keys = upstream(payload.parent / "runtime-source" / method / REVISION)
    from cpa._module import CPAModule

    keys.PERTURBATION_KEY = "condition"
    keys.PERTURBATION_DOSAGE_KEY = "dose"
    keys.MAX_COMB_LENGTH = 1
    names = weights["perturbation_order"]
    if weights["feature_ids"] != [str(gene) for gene in setup["genes"]]:
        raise ValueError("Tahoe D CPA checkpoint feature order differs from the frozen fold")
    schedule_keys = ("epochs", "batch_size", "n_epochs_pretrain_ae", "n_epochs_adv_warmup")
    architecture = {key: value for key, value in FIT.items() if key not in schedule_keys}
    model = CPAModule(n_genes=width, n_perts=len(names), covars_encoder={}, **architecture).to(device).eval()
    model.load_state_dict(weights["state_dict"])

    def predict(controls, groups):
        groups = np.asarray([indices[g] for g in groups])
        perts = torch.tensor([names[f"condition_{i}"] for i in groups], device=device).repeat_interleave(size)
        _, category = np.unique(groups, return_inverse=True)
        category = torch.as_tensor(category, device=device).repeat_interleave(size)
        flat = controls.float().reshape(-1, width)
        values = []
        for index in torch.arange(len(flat), device=device).split(FIT["batch_size"]):
            perturbations = perts[index, None]
            tensors = {keys.X_KEY: flat[index], keys.PERTURBATION_KEY: category[index, None],
                       keys.PERTURBATIONS: perturbations,
                       keys.PERTURBATIONS_DOSAGES: torch.ones_like(perturbations, dtype=torch.float32)}
            values.append(model.get_expression(tensors, n_samples=1)["px"])
        return torch.cat(values).reshape_as(controls)

    return predict


def inputs(payload, method):
    runs = payload / "pilot-runs/O09"
    baseline, feedback = runs / "d-fixed-measured-learning-v1", runs / "c-fixed-reveal-plates-v1"
    candidate, status = MODELS[method]
    candidate = runs / candidate
    membership = payload / "data/manifests/O09.frozen-plate-membership.json"
    acceptance = payload / "runs/O09/c-acceptance.json"
    d_plan = read_document(baseline / "run-spec.json")
    d_receipt = read_document(baseline / "verification.json")
    model_receipt = read_document(candidate / "verification.json")
    accepted = read_document(acceptance)
    digest = file_sha256(membership)
    if ((d_plan["source"], d_plan["task"], d_plan["variant"], tuple(d_plan["budgets"]), d_plan["unit_cost"]) !=
            ("O09", "D", VARIANT, BUDGETS, 1) or d_receipt["status"] != "h100_learning_replays_verified" or
            d_receipt["run_spec_sha256"] != file_sha256(baseline / "run-spec.json") or
            d_plan["feedback_receipt_sha256"] != file_sha256(feedback / "verification.json") or
            any(record["frozen_membership_sha256"] != digest for record in (d_plan, d_receipt, model_receipt, accepted)) or
            (model_receipt["source"], model_receipt["task"], model_receipt["method"], model_receipt["status"]) !=
            ("O09", "C", method, status) or method not in accepted["h100_independent_replay"] or
            set(d_plan["folds"]) != set(d_receipt["folds"]) or set(d_plan["folds"]) != set(model_receipt["folds"])):
        raise ValueError("Tahoe D requires the frozen selection schedules and both independently replayed C model lanes")
    return baseline, feedback, candidate, acceptance, d_plan


def contract(payload, method, root):
    baseline, feedback, candidate, acceptance, plan = inputs(payload, method)
    hashes = {lane: {plate: file_sha256(candidate / lane / f"{plate}.pt") for plate in plan["folds"]}
              for lane in LANES}
    helpers = ("o09_learning_replay.py", "o08_cpa.py" if method == "B11" else "o08_state.py")
    files = (Path(__file__), *(Path(__file__).with_name(name) for name in helpers))
    spec = {"source": "O09", "task": "D", "mode": "learning", "variant": METHOD_VARIANT, "method": method,
            "selection_plan_sha256": file_sha256(baseline / "run-spec.json"),
            "reference_receipt_sha256": file_sha256(baseline / "verification.json"),
            "task_c_acceptance_sha256": file_sha256(acceptance),
            "task_c_model_receipt_sha256": file_sha256(candidate / "verification.json"),
            "checkpoints": hashes, "source_code_sha256": {p.name: file_sha256(p) for p in files},
            "budgets": BUDGETS, "orders": ORDERS, "unit_cost": 1,
            "update": "Visible feedback outcomes minus frozen model predictions, averaged only within each revealed group."}
    write_json(root / "run-spec.json", spec, freeze=True)
    return feedback, candidate, plan, spec


@torch.inference_mode()
def score_fold(payload, method, feedback, candidate, lane, plate, plan, device):
    inputs_dir = feedback / "folds" / plate / "inputs"
    spec_path, matrix = inputs_dir / "run-spec.json", inputs_dir / "inputs.npz"
    spec = read_document(spec_path)
    groups = [i for i, group in enumerate(spec["groups"]) if group["cohort"] == "query"]
    expected = {name: [list(row) for row in order] for name, order in schedules(plate, groups).items()}
    if (file_sha256(spec_path) != plan["input_spec_sha256"] or file_sha256(matrix) != spec["input_sha256"] or
            spec["query_plate"] != plate or len({plate, *spec["feedback_plates"]}) != 3 or
            groups != plan["groups"] or plan["measured_disclosures"] != 2 * len(groups) or plan["schedules"] != expected):
        raise ValueError(f"Tahoe D selection or pool differs from the frozen fold {plate}")
    weights = torch.load(candidate / lane / f"{plate}.pt", map_location="cpu", weights_only=True)
    predict = checkpoint_model(method, spec, weights, payload, device)
    size = spec["cells_per_treatment"], len(spec["genes"])
    with np.load(matrix, allow_pickle=False) as archive:
        predictions = {}
        for role in ("query", "feedback_1", "feedback_2"):
            controls = torch.stack([read_matrix(archive, f"{i}_{role}_controls", size, device) for i in groups])
            expected = predict(controls, groups)
            if expected.shape != controls.shape or not torch.isfinite(expected).all():
                raise ValueError(f"Invalid frozen {method} prediction on {plate} {role}")
            predictions[role] = dict(zip(groups, expected.double(), strict=True))
        heldout = {g: (read_matrix(archive, f"{g}_query", size, device), predictions["query"][g]) for g in groups}

        def reveal(group, number):
            role = f"feedback_{number}"
            return read_matrix(archive, f"{group}_{role}", size, device), predictions[role][group]

        scored = {name: score_order(plan["schedules"][name], groups, reveal, heldout) for name in ORDERS}
    task_c = read_document(candidate / lane / f"{plate}.metrics.json")["scores"]["frozen"]["points"][0]["query_energy"]
    if any(not isclose(row["points"][0]["query_energy"], task_c, rel_tol=1e-10, abs_tol=1e-11)
           for row in scored.values()):
        raise ValueError(f"Restored budget-zero {method} does not reproduce Task C on {plate}")
    return scored


def runtime(method):
    if method == "B11":
        from .population_cpa import runtime as cpa_runtime

        return cpa_runtime()
    from .population_state import runtime as state_runtime

    return state_runtime()


def run(payload, method, root, lane):
    feedback, candidate, plan, _ = contract(payload, method, root)
    device, lock = runtime(method)
    output = root / lane
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    folds = {}
    for plate, fixed in plan["folds"].items():
        file = output / f"{plate}.metrics.json"
        if not file.is_file():
            write_json(file, score_fold(payload, method, feedback, candidate, lane, plate, fixed, device), freeze=True)
        folds[plate] = read_document(file)
        result = {key: row["independent_query_gain"] for key, row in folds[plate].items()}
        print(f"Tahoe D {method} {lane} {plate} H100 learning gains {result}", flush=True)
    write_json(output / "scores.json", {"run_spec_sha256": file_sha256(root / "run-spec.json"), "folds": folds}, freeze=True)


def verify(payload, method, root):
    _, _, plan, recipe = contract(payload, method, root)
    first, replay = root / "primary", root / "replay"
    for name in ("runtime-lock.json", "scores.json"):
        if (first / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Tahoe D {method} replay differs in {name}")
    runtime_lock, result = read_document(first / "runtime-lock.json"), read_document(first / "scores.json")
    if (runtime_lock["device"] != "cuda" or "H100" not in runtime_lock["cuda"]["device_name"] or
            result["run_spec_sha256"] != file_sha256(root / "run-spec.json") or
            set(result["folds"]) != set(plan["folds"])):
        raise ValueError(f"Tahoe D {method} replay must cover every frozen H100 fold")
    folds = {}
    for plate, scores in result["folds"].items():
        file = f"{plate}.metrics.json"
        if any(read_document(root / lane / file) != scores for lane in LANES) or set(scores) != set(ORDERS):
            raise ValueError(f"Tahoe D independent fold scores differ for {method} {plate}")
        folds[plate] = {key: {**record, "points": [{k: v for k, v in point.items() if k != "group_energy"}
                                                  for point in record["points"]]}
                        for key, record in scores.items()}
    summary = {}
    for name in ORDERS:
        rows = [fold[name] for fold in folds.values()]
        gains = [row["independent_query_gain"] for row in rows]
        summary[name] = {"independent_query_gain": mean(gains), "fold_sample_sd": stdev(gains),
                         "plates_with_gain": sum(gain > 0 for gain in gains),
                         "query_budget_auc": mean(row["query_budget_auc"] for row in rows),
                         "points": [{"budget": budget, "query_energy": mean(row["points"][i]["query_energy"] for row in rows),
                                     "unique_revealed_groups": mean(row["points"][i]["unique_revealed_groups"] for row in rows)}
                                    for i, budget in enumerate(BUDGETS)]}
    write_json(root / "verification.json", {
        "source": "O09", "task": "D", "mode": "learning", "variant": METHOD_VARIANT, "method": method,
        "status": "h100_model_learning_replays_verified", "runtime": runtime_lock["cuda"]["device_name"],
        "frozen_membership_sha256": plan["frozen_membership_sha256"],
        "selection_plan_sha256": recipe["selection_plan_sha256"], "run_spec_sha256": result["run_spec_sha256"],
        "budgets": BUDGETS, "query_plates": len(folds), "folds": folds, "summary": summary,
    }, freeze=True)
    print(f"Verified Tahoe D {method} on all {len(folds)} frozen H100 folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--method", choices=MODELS, required=True)
    parser.add_argument("--phase", choices=(*LANES, "verify"), required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            verify(args.payload, args.method, args.root)
        else:
            run(args.payload, args.method, args.root, args.phase)


if __name__ == "__main__":
    main()
