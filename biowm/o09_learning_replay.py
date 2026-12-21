"""Replay a fixed pool of measured Tahoe disclosures against a held-out query plate."""

import argparse
from collections import defaultdict
import fcntl
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .metrics import budget_auc
from .o02_benchmark import file_sha256
from .o03_b_h100 import energy
from .o09_feedback import verify_batch as verify_feedback
from .prefix_models import runtime_lock


VARIANT = "fixed_measured_replay_learning_v1"
BUDGETS = (0, 4, 8, 16)
ORDERS = ("random_order", "coverage_first")


def schedules(plate, query_groups):
    pool = [(group, reveal) for group in query_groups for reveal in (1, 2)]
    seed = int.from_bytes(sha256(f"{VARIANT}/{plate}".encode()).digest(), "big")
    Random(seed).shuffle(pool)
    if len(query_groups) != BUDGETS[-1] or len(set(pool)) != len(pool):
        raise ValueError("Expected two measured disclosures for each of 16 Tahoe query groups")
    covered, first, repeats = set(), [], []
    for entry in pool:
        group, _ = entry
        (repeats if group in covered else first).append(entry)
        covered.add(group)
    return {"random_order": pool[:BUDGETS[-1]], "coverage_first": (first + repeats)[:BUDGETS[-1]]}


def freeze(source, membership, root):
    verify_feedback(source, membership)
    verified = source / "verification.json"
    feedback = read_document(verified)
    folds = {}
    for plate, proof in feedback["folds"].items():
        spec_path = source / "folds" / plate / "inputs/run-spec.json"
        spec = read_document(spec_path)
        if file_sha256(spec_path) != proof["frozen_run_spec_sha256"]:
            raise ValueError(f"Tahoe D source fold differs from Task C verification on {plate}")
        groups = [i for i, group in enumerate(spec["groups"]) if group["cohort"] == "query"]
        folds[plate] = {"input_spec_sha256": proof["frozen_run_spec_sha256"], "groups": groups,
                        "measured_disclosures": len(groups) * 2, "schedules": schedules(plate, groups)}
    write_json(root / "run-spec.json", {"source": "O09", "task": "D", "mode": "learning", "variant": VARIANT,
               "feedback_receipt_sha256": file_sha256(verified), "frozen_membership_sha256": file_sha256(membership),
               "budgets": BUDGETS, "unit_cost": 1, "initial_reference": "matched_vehicle",
               "update": "Group-specific mean residual of the revealed measurements.", "folds": folds}, freeze=True)


def read_matrix(archive, name, size, device):
    values = archive[name]
    if values.shape != size or not np.isfinite(values).all():
        raise ValueError(f"Invalid Tahoe D matrix {name}")
    return torch.as_tensor(values, device=device, dtype=torch.float64)


def score_order(order, groups, read_group, heldout):
    rows, disclosed, offsets = [], defaultdict(list), {}
    previous_budget = 0
    for budget in BUDGETS:
        for group, reveal in order[previous_budget:budget]:
            treated, vehicle = read_group(group, reveal)
            disclosed[group].append((treated - vehicle).mean(dim=0))
            offsets[group] = torch.stack(disclosed[group]).mean(dim=0)
        errors = {group: energy(heldout[group][0], heldout[group][1] + offsets.get(group, 0.0)) for group in groups}
        rows.append({"budget": budget, "unique_revealed_groups": len(disclosed), "query_energy": mean(errors.values()),
                     "group_energy": errors})
        previous_budget = budget
    gain = rows[0]["query_energy"] - rows[-1]["query_energy"]
    return {"points": rows, "independent_query_gain": gain, "gain_per_query": gain / BUDGETS[-1],
            "gain_per_cost_unit": gain / BUDGETS[-1], "query_budget_auc": budget_auc(
                [(row["budget"], row["query_energy"]) for row in rows], max_budget=BUDGETS[-1])}


def score_fold(source, plate, plan, device):
    inputs = source / "folds" / plate / "inputs"
    spec_path, matrix_path = inputs / "run-spec.json", inputs / "inputs.npz"
    spec = read_document(spec_path)
    if (file_sha256(spec_path) != plan["input_spec_sha256"] or file_sha256(matrix_path) != spec["input_sha256"] or
            spec["query_plate"] != plate or len({plate, *spec["feedback_plates"]}) != 3):
        raise ValueError(f"Tahoe D measured pool and query plates differ from the frozen inputs on {plate}")
    groups = [i for i, group in enumerate(spec["groups"]) if group["cohort"] == "query"]
    if groups != plan["groups"] or plan["measured_disclosures"] != 2 * len(groups):
        raise ValueError(f"Invalid frozen Tahoe D pool size on {plate}")
    expected = {key: [list(row) for row in order] for key, order in schedules(plate, groups).items()}
    if plan["schedules"] != expected:
        raise ValueError(f"Invalid frozen Tahoe D selection schedules on {plate}")
    size = spec["cells_per_treatment"], len(spec["genes"])
    with np.load(matrix_path, allow_pickle=False) as archive:
        heldout = {g: (read_matrix(archive, f"{g}_query", size, device),
                       read_matrix(archive, f"{g}_query_controls", size, device)) for g in groups}

        def measured(group, reveal):
            stem = f"{group}_feedback_{reveal}"
            return read_matrix(archive, stem, size, device), read_matrix(archive, stem + "_controls", size, device)

        return {key: score_order(plan["schedules"][key], groups, measured, heldout) for key in ORDERS}


def run(source, root, phase):
    spec_path = root / "run-spec.json"
    spec = read_document(spec_path)
    if (spec["source"], spec["task"], spec["mode"], spec["variant"], tuple(spec["budgets"]), spec["unit_cost"]) != (
            "O09", "D", "learning", VARIANT, BUDGETS, 1):
        raise ValueError("Expected the frozen Tahoe D learning run")
    if spec["feedback_receipt_sha256"] != file_sha256(source / "verification.json"):
        raise ValueError("Tahoe D input source differs from the frozen Task C receipt")
    device, lock = runtime_lock("B03", "cuda")
    output = root / phase
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    folds = {}
    for plate, plan in spec["folds"].items():
        folds[plate] = score_fold(source, plate, plan, device)
        print(f"Scored Tahoe D learning {plate} on {lock['cuda']['device_name']}", flush=True)
    write_json(output / "scores.json", {"run_spec_sha256": file_sha256(spec_path), "folds": folds}, freeze=True)


def verify(root, source, membership):
    verify_feedback(source, membership)
    primary, replay = root / "primary", root / "replay"
    for name in ("scores.json", "runtime-lock.json"):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Tahoe D H100 replay differs in {name}")
    spec = read_document(root / "run-spec.json")
    report = read_document(primary / "scores.json")
    lock = read_document(primary / "runtime-lock.json")
    if (report["run_spec_sha256"] != file_sha256(root / "run-spec.json") or
            spec["feedback_receipt_sha256"] != file_sha256(source / "verification.json") or
            spec["frozen_membership_sha256"] != file_sha256(membership) or
            set(report["folds"]) != set(spec["folds"]) or set(spec["folds"]) != set(read_document(membership)["folds"]) or
            lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"]):
        raise ValueError("Tahoe D replay differs from the frozen plates or CUDA target")
    summaries = {}
    for key in ORDERS:
        values = [fold[key] for fold in report["folds"].values()]
        summaries[key] = {field: mean(row[field] for row in values) for field in (
            "independent_query_gain", "gain_per_query", "gain_per_cost_unit", "query_budget_auc")}
        summaries[key]["plates_with_gain"] = sum(row["independent_query_gain"] > 0 for row in values)
        summaries[key]["points"] = [{"budget": budget, "query_energy": mean(row["points"][i]["query_energy"] for row in values),
                                     "unique_revealed_groups": mean(row["points"][i]["unique_revealed_groups"] for row in values)}
                                    for i, budget in enumerate(BUDGETS)]
    folds = {plate: {key: {**{k: v for k, v in row.items() if k != "points"},
                          "points": [{k: v for k, v in point.items() if k != "group_energy"} for point in row["points"]]}
                     for key, row in scores.items()} for plate, scores in report["folds"].items()}
    write_json(root / "verification.json", {"source": "O09", "task": "D", "mode": "learning", "variant": VARIANT,
               "status": "h100_learning_replays_verified", "runtime": lock["cuda"]["device_name"],
               "frozen_membership_sha256": spec["frozen_membership_sha256"], "budgets": BUDGETS,
               "run_spec_sha256": report["run_spec_sha256"], "query_plates": len(folds),
               "measured_disclosures": sum(fold["measured_disclosures"] for fold in spec["folds"].values()),
               "folds": folds, "summary": summaries}, freeze=True)
    print(f"Verified Tahoe D learning H100 primary and replay on {len(folds)} query plates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--frozen-membership", type=Path, required=True)
    parser.add_argument("--phase", required=True, choices=("freeze", "primary", "replay", "verify"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "freeze":
            freeze(args.source, args.frozen_membership, args.root)
        elif args.phase == "verify":
            verify(args.root, args.source, args.frozen_membership)
        else:
            run(args.source, args.root, args.phase)


if __name__ == "__main__":
    main()
