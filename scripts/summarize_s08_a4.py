"""Summarize independently replayed S08 A4 candidates on the audited cohort."""

import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev, variance
from time import sleep

from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import paired
from scripts.run_s08_a4 import LANES, METHODS, RUN, VARIANT, weights_for
from scripts.stage_s08_a4_publication import stage_publication
from scripts.summarize_a4_paired_reveal import VIEWS, paired_scores


IDENTITY = ("S08", "A4", VARIANT)
COHORT = ("candidate_windows", "revealed_windows", "scored_windows", "scored_cells", "observed_update_windows")


def identity(document):
    return tuple(document[key] for key in ("source", "task", "variant"))


def describe(values):
    return {"mean": mean(values), "sample_sd": stdev(values), "sample_variance": variance(values)}


def fold_result(root, method, fold, assignments, plan_digest, cohort, reference):
    first, replay = [(root / lane / f"fold-{fold}.json").read_bytes() for lane in LANES]
    row = json.loads(first)
    if (first != replay or row["fold"] != int(fold) or row["run_spec_sha256"] != plan_digest
            or row["groups"].keys() != {group for group, partition in assignments.items() if partition == "test"}):
        raise ValueError(f"S08 A4 {method} scoring differs across replays or splits in fold {fold}")
    acquisitions = {}
    for group, entry in row["groups"].items():
        if {key: entry[key] for key in COHORT} != cohort[group]:
            raise ValueError(f"S08 A4 {method} does not match the audited cohort for {group}")
        if entry["persistence"] != reference.setdefault(group, entry["persistence"]):
            raise ValueError(f"S08 A4 {method} has a different persistence reference for {group}")
        for name in ("model", "persistence"):
            if entry[name] != paired(*(entry[name][view] for view in VIEWS)):
                raise ValueError(f"S08 A4 {method} has an invalid acquisition score for {group}")
        acquisitions[group] = {"fold": int(fold), **paired_scores(entry["model"], entry["persistence"])}
    for name in ("model", "persistence"):
        expected = paired(*(mean(group[name][view] for group in row["groups"].values()) for view in VIEWS))
        if expected != row["scores"][name]:
            raise ValueError(f"S08 A4 {method} has an invalid fold mean for {name} in fold {fold}")
    return row, acquisitions, sha256(first).hexdigest()


def verified_folds(root, baseline, original, baseline_digest, cohort, method, reference):
    proof_path = root / "verification.json"
    proof = read_document(proof_path)
    plan_path = root / "run-spec.json"
    plan = read_document(plan_path)
    folds = original["splits"]
    if (identity(proof) != IDENTITY or identity(plan) != IDENTITY
            or proof["method"] != method or plan["method"] != method
            or proof["status"] != "h100_candidate_replays_verified" or proof["folds"].keys() != folds.keys()
            or plan["baseline_protocol_sha256"] != baseline_digest or plan["splits"] != folds):
        raise ValueError(f"S08 A4 {method} does not match the frozen protocol")
    lock_paths = {lane: root / lane / "runtime-lock.json" for lane in LANES}
    locks = [read_document(path) for path in lock_paths.values()]
    if (locks[0] != locks[1] or locks[0]["device"] != "cuda" or "H100" not in locks[0]["cuda"]["device_name"]
            or not locks[0]["deterministic_algorithms"] or locks[0]["cuda"]["allow_tf32"]):
        raise ValueError(f"S08 A4 {method} does not have two matching deterministic H100 runs")
    _, weights, _ = weights_for(baseline, original, method)
    hashes = {fold: {lane: digest(path) for lane, path in paths.items()} for fold, paths in weights.items()}
    if plan["checkpoint_sha256"] != hashes:
        raise ValueError(f"S08 A4 {method} weights differ from verified A1")

    results, acquisitions, replay_hashes = {}, {}, {}
    plan_digest = digest(plan_path)
    for fold, assignments in folds.items():
        row, groups, replay_hashes[fold] = fold_result(root, method, fold, assignments, plan_digest, cohort, reference)
        if proof["folds"][fold] != row:
            raise ValueError(f"S08 A4 {method} verification differs from fold {fold}")
        acquisitions.update(groups)
        results[fold] = paired_scores(row["scores"]["model"], row["scores"]["persistence"])
    evidence = {"run_spec_sha256": plan_digest, "verification_sha256": digest(proof_path),
                "pairwise_identical_fold_sha256": replay_hashes,
                "runtime_lock_sha256": {lane: digest(path) for lane, path in lock_paths.items()},
                "runtime": locks[0], "scoring_code_sha256": plan["scoring_code_sha256"], "checkpoint_sha256": hashes}
    if "staged_fold_plan_sha256" in plan:
        stage = root / "ready-folds"
        staged_plans = {fold: digest(stage / f"fold-{fold}.run-spec.json") for fold in folds}
        if method != "B07" or plan["staged_fold_plan_sha256"] != staged_plans:
            raise ValueError(f"S08 A4 {method} staged plan fingerprints differ from the combined plan")
        for fold, assignments in folds.items():
            staged, _, _ = fold_result(stage, method, fold, assignments, staged_plans[fold], cohort, reference)
            if {**staged, "run_spec_sha256": plan_digest} != proof["folds"][fold]:
                raise ValueError(f"S08 A4 {method} staging differs from the verified fold {fold}")
        evidence["staged_fold_plan_sha256"] = staged_plans
    if "rng_policy" in plan:
        evidence["rng_policy"] = plan["rng_policy"]
    return results, acquisitions, evidence


def frozen_cohort(payload, audit_path):
    audit = read_document(audit_path)
    baseline = payload / "runs/S08/a1-nuclear-prefix-v1"
    baseline_path = baseline / "run-spec.json"
    original = read_document(baseline_path)
    baseline_digest = digest(baseline_path)
    cohort = audit["groups"]
    held_out = [group for split in original["splits"].values() for group, role in split.items() if role == "test"]
    groups = set(held_out)
    if (identity(audit) != IDENTITY or audit["status"] != "independent_prospective_cohort_counts_verified"
            or audit["a1_run_spec_sha256"] != baseline_digest or cohort.keys() != groups or len(held_out) != len(groups)
            or {key: sum(row[key] for row in cohort.values()) for key in COHORT} != audit["totals"]):
        raise ValueError("S08 A4 cohort audit does not match the frozen acquisitions")
    return baseline, original, baseline_digest, audit


def staged_b07_fold(payload, audit_path, fold):
    baseline, original, baseline_digest, audit = frozen_cohort(payload, audit_path)
    root = payload / "pilot-runs/S08" / RUN
    request = read_document(root / "request.json")
    if identity(request) != IDENTITY or "B07" not in request["methods"] or fold not in original["splits"]:
        raise ValueError(f"S08 A4 B07 fold {fold} is outside the frozen request")
    cohort = audit["groups"]
    reference = {}
    verified_folds(root / "B01", baseline, original, baseline_digest, cohort, "B01", reference)

    stage = root / "B07/ready-folds"
    plan_path = stage / f"fold-{fold}.run-spec.json"
    plan = read_document(plan_path)
    assignments = original["splits"][fold]
    expected, weights, _ = weights_for(baseline, original, "B07", stage_ready_folds=True)
    if fold not in weights:
        raise ValueError(f"S08 A4 B07 staged fold {fold} has no verified A1 checkpoint pair")
    checkpoints = {fold: {lane: digest(path) for lane, path in weights[fold].items()}}
    if (identity(plan) != IDENTITY or plan["method"] != "B07" or plan["splits"] != {fold: assignments}
            or plan["baseline_protocol_sha256"] != baseline_digest or plan["checkpoint_sha256"] != checkpoints):
        raise ValueError(f"S08 A4 B07 staged fold {fold} does not match the verified A1 replay")
    for key, expected_key in (("frame_minutes", "frame_minutes"), ("history_frames", "history_frames"),
                              ("forecast_frames", "horizon_frames"), ("stride_frames", "stride_frames")):
        if plan[key] != original[expected_key]:
            raise ValueError(f"S08 A4 B07 staged fold {fold} has a different {key}")
    locks = {lane: stage / lane / "runtime-lock.json" for lane in LANES}
    if (expected["device"] != "cuda" or "H100" not in expected["cuda"]["device_name"]
            or not expected["deterministic_algorithms"] or expected["cuda"]["allow_tf32"]
            or any(read_document(path) != expected for path in locks.values())):
        raise ValueError("S08 A4 B07 staged scores require the verified A1 H100 runtime")
    plan_digest = digest(plan_path)
    row, groups, replay_digest = fold_result(stage, "B07", fold, assignments, plan_digest, cohort, reference)
    if digest(plan_path) != plan_digest:
        raise ValueError("S08 A4 B07 staged scoring plan changed during validation")
    return {
        "source": "S08", "task": "A4", "variant": VARIANT, "method": "B07", "fold": int(fold),
        "status": "h100_staged_fold_independent_replay_verified",
        "cohort_audit_sha256": digest(audit_path),
        "baseline_a1_protocol_sha256": baseline_digest,
        "fold_plan_sha256": plan_digest, "pairwise_identical_fold_sha256": replay_digest,
        "scoring_code_sha256": plan["scoring_code_sha256"],
        "checkpoint_sha256": checkpoints[fold],
        "runtime_lock_sha256": {lane: digest(path) for lane, path in locks.items()},
        "cohort": {key: sum(cohort[group][key] for group in groups) for key in COHORT},
        "fold_scores": paired_scores(row["scores"]["model"], row["scores"]["persistence"]),
        "acquisitions": groups,
    }


def requested_methods(root):
    request = read_document(root / "request.json")
    methods = request["methods"]
    if identity(request) != IDENTITY or not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError("Invalid S08 A4 candidate request")
    return methods


def summarize(payload, audit_path):
    baseline, original, baseline_digest, audit = frozen_cohort(payload, audit_path)
    cohort = audit["groups"]
    root = payload / "pilot-runs/S08" / RUN
    methods = requested_methods(root)
    reference, results = {}, {}
    for method in methods:
        if not (root / method / "verification.json").is_file():
            continue
        folds, acquisitions, evidence = verified_folds(root / method, baseline, original, baseline_digest, cohort, method, reference)
        results[method] = {
            "evidence": evidence,
            "folds": folds,
            "fold_statistics": {score: {view: describe([row[score][view] for row in folds.values()]) for view in VIEWS}
                                for score in ("model_nmae", "persistence_nmae", "persistence_minus_model_nmae")},
            "model_gain_minus_persistence_gain": describe([row["model_gain_minus_persistence_gain"] for row in folds.values()]),
            "folds_with_lower_model_nmae": {view: sum(row["persistence_minus_model_nmae"][view] > 0 for row in folds.values())
                                            for view in VIEWS},
            "acquisitions": acquisitions,
            "acquisitions_with_lower_model_nmae": {
                view: sum(row["persistence_minus_model_nmae"][view] > 0 for row in acquisitions.values())
                for view in VIEWS
            },
        }
    return {"source": "S08", "task": "A4", "variant": VARIANT, "cohort_audit_sha256": digest(audit_path),
            "baseline_a1_protocol_sha256": baseline_digest,
            "cohort_totals": audit["totals"], "requested_methods": methods,
            "awaiting_independent_replay": [method for method in methods if method not in results],
            "verified_methods": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--cohort-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--require-complete", action="store_true", help="require independently verified results for all requested methods")
    mode.add_argument("--wait-for-complete", action="store_true", help="wait for and verify all requested methods")
    mode.add_argument("--staged-b07-fold", choices=("1", "2"), help="verify one staged B07 fold independently")
    parser.add_argument("--wait-for-staged", action="store_true", help="wait for the two staged scoring receipts")
    parser.add_argument("--publication-template", type=Path, help="existing S08 A4 results page")
    parser.add_argument("--publication-output", type=Path, help="stage a verified results bundle in this directory")
    args = parser.parse_args()
    if args.wait_for_staged and (args.staged_b07_fold is None or args.output is None):
        parser.error("--wait-for-staged requires a staged fold and an output file")
    if args.wait_for_complete and args.output is None:
        parser.error("--wait-for-complete requires an output file")
    if args.publication_output or args.publication_template:
        if not (args.publication_output and args.publication_template and args.wait_for_complete):
            parser.error("publication staging requires --wait-for-complete, --publication-template and --publication-output")
    with ExitStack() as stack:
        if args.wait_for_staged or args.wait_for_complete:
            lock = stack.enter_context(args.output.with_suffix(".lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"S08 A4 output already has a writer: {args.output}") from None
            root = args.payload / "pilot-runs/S08" / RUN
            if args.wait_for_staged:
                stage = root / "B07/ready-folds"
                paths = [stage / lane / f"fold-{args.staged_b07_fold}.json" for lane in LANES]
                print(f"Waiting for S08 A4 B07 fold {args.staged_b07_fold} primary and replay receipts", flush=True)
            else:
                methods = requested_methods(root)
                paths = [root / method / "verification.json" for method in methods]
                print(f"Waiting for complete independent S08 A4 results for {', '.join(methods)}", flush=True)
            while not all(path.is_file() for path in paths):
                sleep(15)
        report = (staged_b07_fold(args.payload, args.cohort_audit, args.staged_b07_fold)
                  if args.staged_b07_fold else summarize(args.payload, args.cohort_audit))
        if (args.require_complete or args.wait_for_complete) and report["awaiting_independent_replay"]:
            raise SystemExit("Independent replay pending: " + ", ".join(report["awaiting_independent_replay"]))
        if args.output is None:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        else:
            write_json(args.output, report, freeze=args.staged_b07_fold is not None)
            if args.publication_output:
                stage_publication(args.payload, args.cohort_audit, report, args.publication_template, args.publication_output)
                print(f"Staged verified S08 A4 publication: {args.publication_output}", flush=True)
            if args.wait_for_staged:
                print(f"Verified S08 A4 B07 fold {args.staged_b07_fold}: {args.output}", flush=True)
            elif args.wait_for_complete:
                print(f"Verified complete S08 A4 results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
