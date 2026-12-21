"""Score two fixed Tahoe feedback rounds and an independent retention cohort on H100."""

import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .metrics import budget_auc
from .o02_benchmark import file_sha256
from .o03_b_h100 import energy
from .o09_b_reference import METHODS, verify
from .prefix_models import runtime_lock


VARIANT = "fixed_reveal_plates_v1"
BUDGETS = (0, 1, 2)
POLICIES = ("frozen", "cumulative_residual")


def check_partition(spec):
    heldout = {spec["query_plate"], spec["retention_plate"], *spec["feedback_plates"]}
    if (len(spec["feedback_plates"]) != 2 or len(heldout) != 4 or
            any(group["fit_plate"] in heldout for group in spec["groups"])):
        raise ValueError("Tahoe C input uses overlapping role plates")
    keys = {(str(group["condition"]), group["cell_line"]) for group in spec["groups"]}
    if len(keys) != len(spec["groups"]):
        raise ValueError("Tahoe C query and retention groups must be distinct")
    for group in spec["groups"]:
        expected = {"query", "feedback_1", "feedback_2"} if group["cohort"] == "query" else {"retention"}
        if (group["cohort"] not in ("query", "retention") or set(group["measured"]) != expected or
                set(group["controls"]) != expected):
            raise ValueError("Tahoe C role inputs do not match the frozen cohort")


def load_pairs(spec, archive, device):
    groups = spec["groups"]
    expected = {f"{i}_{key}" for i, group in enumerate(groups)
                for key in ("fit", *group["measured"], *(f"{role}_controls" for role in group["controls"]))}
    if set(archive.files) != expected:
        raise ValueError("Tahoe C input keys differ from frozen roles")
    size = spec["cells_per_treatment"], len(spec["genes"])

    def matrix(key):
        values = archive[key]
        if values.shape != size or not np.isfinite(values).all():
            raise ValueError(f"Invalid Tahoe C input matrix {key}")
        return torch.as_tensor(values, dtype=torch.float64, device=device)

    by_method = {method: defaultdict(list) for method in METHODS}
    for i, group in enumerate(groups):
        fit = matrix(f"{i}_fit").mean(dim=0, keepdim=True)
        for role in group["measured"]:
            truth = matrix(f"{i}_{role}")
            vehicle = matrix(f"{i}_{role}_controls")
            by_method["matched_training_mean"][role].append((truth, fit.expand_as(truth)))
            by_method["matched_vehicle"][role].append((truth, vehicle))
    return by_method


def curves(pairs, device, features):
    result = {policy: [] for policy in POLICIES}
    zero = torch.zeros(features, device=device, dtype=torch.float64)
    observed, residuals = [], []

    def score(cohort, offset):
        return mean(energy(truth, base + offset) for truth, base in cohort)

    for budget in BUDGETS:
        if budget:
            revealed = pairs[f"feedback_{budget}"]
            observed.extend(revealed)
            residuals.append(torch.stack([(truth - base).mean(dim=0) for truth, base in revealed]).mean(dim=0))
        feedback_offset = torch.stack(residuals).mean(dim=0) if residuals else zero
        for policy, offset in (("frozen", zero), ("cumulative_residual", feedback_offset)):
            result[policy].append({"budget": budget, "query_energy": score(pairs["query"], offset),
                                   "retention_energy": score(pairs["retention"], offset),
                                   "revealed_feedback_fit_energy": score(observed, offset) if observed else None})
    return {policy: {"points": points, "query_budget_auc": budget_auc(
                [(p["budget"], p["query_energy"]) for p in points], max_budget=BUDGETS[-1])}
            for policy, points in result.items()}


def run(inputs, output):
    spec_path, matrix_path = inputs / "run-spec.json", inputs / "inputs.npz"
    spec = read_document(spec_path)
    if (spec["source"], spec["task"], spec["variant"], tuple(spec["budgets"])) != ("O09", "C", VARIANT, BUDGETS):
        raise ValueError("Expected the frozen Tahoe C fixed-reveal benchmark")
    if file_sha256(matrix_path) != spec["input_sha256"]:
        raise ValueError("Tahoe C input arrays differ from the frozen run")
    check_partition(spec)
    device, lock = runtime_lock("B03", "cuda")
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"source": "O09", "task": "C", "variant": VARIANT,
               "benchmark_spec_sha256": file_sha256(spec_path), "methods": METHODS, "policies": POLICIES,
               "budgets": BUDGETS, "metric": "Empirical energy V statistic, equal weight per group.",
               "update": "Shared mean residual of revealed feedback, equal weight per round and group."}, freeze=True)
    with np.load(matrix_path, allow_pickle=False) as archive:
        pairs = load_pairs(spec, archive, device)
    scores = {method: curves(pairs[method], device, len(spec["genes"])) for method in METHODS}
    write_json(output / "summary.json", {"source": "O09", "task": "C", "variant": VARIANT,
               "query_plate": spec["query_plate"], "retention_plate": spec["retention_plate"],
               "feedback_plates": spec["feedback_plates"], "query_groups": len(pairs[METHODS[0]]["query"]),
               "retention_groups": len(pairs[METHODS[0]]["retention"]), "scores": scores})
    print(f"Scored Tahoe C {spec['query_plate']} on {lock['cuda']['device_name']}", flush=True)


def verify_batch(root, frozen_path):
    batch, frozen = read_document(root / "batch-spec.json"), read_document(frozen_path)
    digest = file_sha256(frozen_path)
    if (batch["source"], batch["task"], batch["variant"], batch["frozen_membership_sha256"]) != (
            "O09", "C", VARIANT, digest) or set(batch["folds"]) != set(frozen["folds"]):
        raise ValueError("Tahoe C scoring batch differs from the frozen plates")
    folds = {}
    for plate, run_hash in batch["folds"].items():
        fold = root / "folds" / plate
        spec = read_document(fold / "inputs/run-spec.json")
        result = verify(fold, task="C", variant=VARIANT)
        check_partition(spec)
        training = set(frozen["folds"][plate]["train_plates"])
        used_training = {spec["retention_plate"], *spec["feedback_plates"], *(group["fit_plate"] for group in spec["groups"])}
        if (result["query_plate"] != plate or result["frozen_run_spec_sha256"] != run_hash or
                spec["frozen_membership_sha256"] != digest or
                not used_training.issubset(training) or set(result["scores"]) != set(METHODS) or
                any(spec[key] != result[key] for key in ("retention_plate", "feedback_plates"))):
            raise ValueError(f"Tahoe C scoring receipt differs from the frozen fold {plate}")
        folds[plate] = result

    summary = {}
    for method in METHODS:
        policies = {}
        for policy in POLICIES:
            rows = [fold["scores"][method][policy] for fold in folds.values()]
            curve = []
            for budget in BUDGETS:
                points = [row["points"][budget] for row in rows]
                curve.append({"budget": budget, "query_energy": mean(row["query_energy"] for row in points),
                              "retention_energy": mean(row["retention_energy"] for row in points),
                              "revealed_feedback_fit_energy": mean(row["revealed_feedback_fit_energy"] for row in points) if budget else None})
            policies[policy] = {"points": curve, "query_budget_auc": mean(row["query_budget_auc"] for row in rows)}
        fixed, adapted = policies["frozen"], policies["cumulative_residual"]
        summary[method] = {**policies, "query_budget_auc_gain": fixed["query_budget_auc"] - adapted["query_budget_auc"],
                           "query_energy_gain": [a["query_energy"] - b["query_energy"] for a, b in zip(fixed["points"], adapted["points"], strict=True)],
                           "retention_energy_change": [b["retention_energy"] - a["retention_energy"] for a, b in zip(fixed["points"], adapted["points"], strict=True)]}
    write_json(root / "verification.json", {"source": "O09", "task": "C", "variant": VARIANT,
               "status": "h100_plate_feedback_replays_verified", "frozen_membership_sha256": digest,
               "query_plates": len(folds), "query_groups": sum(row["query_groups"] for row in folds.values()),
               "retention_groups": sum(row["retention_groups"] for row in folds.values()),
               "folds": folds, "summary": summary}, freeze=True)
    print(f"Verified all {len(folds)} Tahoe C H100 primary and replay folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-batch", type=Path)
    parser.add_argument("--frozen-membership", type=Path)
    args = parser.parse_args()
    if args.verify_batch is not None:
        if args.inputs is not None or args.output is not None or args.frozen_membership is None:
            parser.error("Batch verification requires --verify-batch and --frozen-membership")
        verify_batch(args.verify_batch.resolve(), args.frozen_membership.resolve())
    elif args.inputs is None or args.output is None or args.frozen_membership is not None:
        parser.error("Fold scoring requires --inputs and --output")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.inputs.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
