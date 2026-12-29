"""Score the frozen Tahoe B candidate with measured references on H100."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .metrics import budget_auc
from .o02_benchmark import file_sha256
from .o03_b_h100 import energy
from .prefix_models import runtime_lock


VARIANT = "known_condition_plate_pilot_v1"
ALL_ELIGIBLE_VARIANT = "known_condition_plate_all_eligible_v1"
BUDGETS = (0, 1)
METHODS = ("matched_training_mean", "matched_vehicle")
ROLES = ("fit", "support", "query", "support_controls", "query_controls")


def run(inputs, output, *, variant=VARIANT):
    spec_path = inputs / "run-spec.json"
    spec = read_document(spec_path)
    if (spec["source"], spec["task"], spec["variant"], tuple(spec["budgets"])) != ("O09", "B", variant, BUDGETS):
        raise ValueError("Expected the selected Tahoe known-condition plate protocol")
    if variant == ALL_ELIGIBLE_VARIANT and len(spec["groups"]) != spec["coverage_by_query_plate"][spec["query_plate"]]["eligible_groups"]:
        raise ValueError("Expanded Tahoe input does not contain every eligible group")
    input_path = inputs / "inputs.npz"
    if file_sha256(input_path) != spec["input_sha256"]:
        raise ValueError("Tahoe input arrays differ from the frozen run")
    if spec["query_plate"] == spec["support_plate"] or any(
            group["fit_plate"] in (spec["query_plate"], spec["support_plate"]) for group in spec["groups"]):
        raise ValueError("Tahoe fit, support and query use overlapping plates")

    device, lock = runtime_lock("B03", "cuda")
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"source": "O09", "task": "B", "variant": variant,
               "benchmark_spec_sha256": file_sha256(spec_path), "methods": METHODS, "budgets": BUDGETS,
               "update": "Mean residual in the revealed support group.",
               "metric": "Empirical energy V statistic, equal weight per condition and cell-line group."}, freeze=True)
    size = spec["cells_per_treatment"], len(spec["genes"])
    condition_keys = [(str(group["condition"]), group["cell_line"]) for group in spec["groups"]]
    if not condition_keys or len(set(condition_keys)) != len(condition_keys):
        raise ValueError("Tahoe reference scoring requires unique condition and cell-line groups")
    scores = {method: {budget: [] for budget in BUDGETS} for method in METHODS}
    with np.load(input_path, allow_pickle=False) as archive:
        if set(archive.files) != {f"{i}_{role}" for i in range(len(condition_keys)) for role in ROLES}:
            raise ValueError("Tahoe input matrices do not match the frozen groups")
        for i in range(len(condition_keys)):
            matrices = [archive[f"{i}_{role}"] for role in ROLES]
            if any(matrix.shape != size or not np.isfinite(matrix).all() for matrix in matrices):
                raise ValueError("Tahoe has nonfinite or incorrectly sized group measurements")
            fit, support, truth, support_vehicle, query_vehicle = (
                torch.as_tensor(matrix, device=device, dtype=torch.float64) for matrix in matrices
            )
            initial = fit.mean(dim=0, keepdim=True).expand_as(truth)
            for method, base, support_prediction in (("matched_training_mean", initial, initial),
                                                      ("matched_vehicle", query_vehicle, support_vehicle)):
                offset = (support - support_prediction).mean(dim=0)
                scores[method][0].append(energy(truth, base))
                scores[method][1].append(energy(truth, base + offset))

    results = {}
    for method, rows in scores.items():
        points = [(budget, mean(values)) for budget, values in rows.items()]
        results[method] = {"budget_auc": budget_auc(points, max_budget=BUDGETS[-1]),
                           "points": [{"budget": budget, "query_macro_energy": value, "group_scores": rows[budget]}
                                      for budget, value in points]}
    write_json(output / "summary.json", {"source": "O09", "task": "B", "variant": variant,
               "query_plate": spec["query_plate"], "support_plate": spec["support_plate"],
               "groups": len(condition_keys), "scores": results})
    print(f"Tahoe B scored {len(condition_keys)} groups on {lock['cuda']['device_name']}", flush=True)


def verify(root, task="B", variant=VARIANT):
    primary, replay = root / "primary", root / "replay"
    for filename in ("runtime-lock.json", "fit-spec.json", "summary.json"):
        if (primary / filename).read_bytes() != (replay / filename).read_bytes():
            raise ValueError(f"Tahoe independent replay differs in {filename}")
    spec_path = root / "inputs/run-spec.json"
    spec_hash = file_sha256(spec_path)
    lock = read_document(primary / "runtime-lock.json")
    fit = read_document(primary / "fit-spec.json")
    spec = read_document(spec_path)
    summary = read_document(primary / "summary.json")
    if (fit["benchmark_spec_sha256"] != spec_hash or
            spec["input_sha256"] != file_sha256(root / "inputs/inputs.npz") or
            (summary["source"], summary["task"], summary["variant"]) != ("O09", task, variant) or
            lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"]):
        raise ValueError("Tahoe replay does not match the frozen CUDA candidate")
    result = {"status": "h100_replay_verified", "runtime": lock["cuda"]["device_name"],
              "frozen_run_spec_sha256": spec_hash, **summary}
    write_json(root / "verification.json", result, freeze=True)
    return result


def verify_original_groups(spec, receipt, parent):
    original_spec = read_document(parent / "inputs/run-spec.json")
    original = verify(parent)
    count = spec["parent_groups"]
    if (spec["parent_run_spec_sha256"] != original["frozen_run_spec_sha256"]
            or spec["genes"] != original_spec["genes"] or spec["groups"][:count] != original_spec["groups"]
            or spec["support_plate"] != original_spec["support_plate"] or count != original["groups"]):
        raise ValueError(f"Expanded Tahoe changed the original task on {spec['query_plate']}")
    for method in METHODS:
        for candidate, before in zip(receipt["scores"][method]["points"], original["scores"][method]["points"], strict=True):
            if candidate["budget"] != before["budget"] or candidate["group_scores"][:count] != before["group_scores"]:
                raise ValueError(f"Expanded Tahoe did not reproduce the original group scores on {spec['query_plate']}")
    return count


def verify_batch(root, frozen_path, *, variant=VARIANT, parent=None):
    batch = read_document(root / "batch-spec.json")
    frozen = read_document(frozen_path)
    frozen_hash = file_sha256(frozen_path)
    if (batch["source"], batch["task"], batch["variant"], batch["frozen_membership_sha256"]) != (
            "O09", "B", variant, frozen_hash) or set(batch["folds"]) != set(frozen["folds"]):
        raise ValueError("Tahoe batch does not cover the frozen query plates")
    if (parent is not None) != (variant == ALL_ELIGIBLE_VARIANT):
        raise ValueError("Expanded Tahoe verification requires the original 16-group batch")

    folds = {}
    for plate, spec_hash in batch["folds"].items():
        output = root / "folds" / plate
        spec = read_document(output / "inputs/run-spec.json")
        receipt = verify(output, variant=variant)
        if (receipt["query_plate"] != plate or receipt["frozen_run_spec_sha256"] != spec_hash or
                spec["frozen_membership_sha256"] != frozen_hash or
                spec["support_plate"] != receipt["support_plate"] or
                spec["support_plate"] not in frozen["folds"][plate]["train_plates"] or
                receipt["groups"] != len(spec["groups"]) or set(receipt["scores"]) != set(METHODS)):
            raise ValueError(f"Tahoe batch fold receipt differs from the frozen query for {plate}")
        info = {method: {"budget_auc": score["budget_auc"],
                         "budget_0": score["points"][0]["query_macro_energy"],
                         "budget_1": score["points"][1]["query_macro_energy"]}
                for method, score in receipt["scores"].items()}
        folds[plate] = {"support_plate": receipt["support_plate"], "groups": receipt["groups"],
                        "conditions": len({str(row["condition"]) for row in spec["groups"]}),
                        "scores": info, "frozen_run_spec_sha256": spec_hash}
        if parent is not None:
            if len(spec["groups"]) != spec["coverage_by_query_plate"][plate]["eligible_groups"]:
                raise ValueError(f"Expanded Tahoe verification found missing eligible groups on {plate}")
            folds[plate]["parent_groups_reproduced"] = verify_original_groups(spec, receipt, parent / "folds" / plate)

    summary = {}
    for method in METHODS:
        rows = [fold["scores"][method] for fold in folds.values()]
        values = [row["budget_auc"] for row in rows]
        summary[method] = {"plate_macro_budget_auc": mean(values), "median_plate_budget_auc": median(values),
                           "plate_macro_budget_0": mean(row["budget_0"] for row in rows),
                           "plate_macro_budget_1": mean(row["budget_1"] for row in rows),
                           "plates_improved_after_support": sum(row["budget_1"] < row["budget_0"] for row in rows)}
    write_json(root / "verification.json", {"status": "h100_plate_replays_verified", "source": "O09", "task": "B",
               "variant": variant, "frozen_membership_sha256": frozen_hash, "query_plates": len(folds),
               "query_groups": sum(fold["groups"] for fold in folds.values()), "folds": folds, "summary": summary,
               "plates_where_vehicle_has_lower_auc": sum(fold["scores"]["matched_vehicle"]["budget_auc"] <
                   fold["scores"]["matched_training_mean"]["budget_auc"] for fold in folds.values())}, freeze=True)
    print(f"Verified all {len(folds)} Tahoe B H100 primary and replay folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    verify_mode = parser.add_mutually_exclusive_group()
    verify_mode.add_argument("--verify-root", type=Path)
    verify_mode.add_argument("--verify-batch", type=Path)
    parser.add_argument("--frozen-membership", type=Path)
    parser.add_argument("--variant", choices=(VARIANT, ALL_ELIGIBLE_VARIANT), default=VARIANT)
    parser.add_argument("--parent-root", type=Path)
    args = parser.parse_args()
    if args.verify_batch is not None:
        if args.inputs is not None or args.output is not None or args.frozen_membership is None:
            parser.error("Batch verification requires only --verify-batch and --frozen-membership")
        verify_batch(args.verify_batch.resolve(), args.frozen_membership.resolve(), variant=args.variant,
                     parent=args.parent_root.resolve() if args.parent_root else None)
        return
    if args.frozen_membership is not None or args.parent_root is not None:
        parser.error("--frozen-membership and --parent-root are only used with --verify-batch")
    if args.verify_root is not None:
        if args.inputs is not None or args.output is not None:
            parser.error("Use only --verify-root for replay verification")
        result = verify(args.verify_root.resolve(), variant=args.variant)
        for method, scores in result["scores"].items():
            print(f"{method}: {scores['budget_auc']:.6f}", flush=True)
        return
    if args.inputs is None or args.output is None:
        parser.error("Scoring requires --inputs and --output")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs.resolve(), args.output.resolve(), variant=args.variant)


if __name__ == "__main__":
    main()
