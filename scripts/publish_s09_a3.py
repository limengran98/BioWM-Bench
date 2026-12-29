"""Interface-check and re-score the verified S09 A3 checkpoints on H100."""

import argparse
import fcntl
from math import isclose
from pathlib import Path
from shutil import copyfile
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_models import runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s09_adapter import CONVERSION, VARIANT, S09Adapter, paired_source
from biowm.s09_a3_fixed_h100 import SUBSTEPS, paths as fixed_paths
from biowm.s09_a3_knot_cde import MAX_REPORTER_VARIATION
from biowm.s09_paired_models import PairedEndpoint, prepare_fold, score_endpoints
from scripts.audit_s09_fixed_primary import review as review_fixed_primary, training_cost


METHODS = ("B03", "B05")
FOLDS = ("1", "2", "3")


def checked_evidence(pilot, method, baseline, source_spec, *, fixed_lanes=None):
    suffix = "-fixed" if fixed_lanes is not None else ""
    receipt_path = pilot / f"A3.{method}{suffix}-h100-verification.json"
    receipt = read_document(receipt_path)
    first, replay = (pilot / receipt[name] for name in ("primary", "replay"))
    if ((receipt["source"], receipt["task"], receipt["variant"], receipt["methods"], receipt["status"]) !=
            ("S09", "A3", VARIANT, [method], "h100_replay_verified") or set(receipt["folds"]) != set(FOLDS)):
        raise ValueError(f"Expected the independently replayed S09 A3 result for {method}")
    spec = read_document(first / "run-spec.json")
    device, runtime = runtime_lock(method, "cuda")
    if (spec["baseline_protocol_sha256"] != digest(baseline / "run-spec.json") or
            spec["splits"] != source_spec["splits"] or spec["marker_columns"] != source_spec["marker_columns"] or
            spec["source_sha256"] != source_spec["source_sha256"] or
            spec["history_frames"] != source_spec["history_frames"] or
            runtime != read_document(first / "runtime-lock.json") or "H100" not in runtime["cuda"]["device_name"]):
        raise ValueError(f"S09 A3 {method} fit or runtime differs from the frozen paired protocol")
    if fixed_lanes is not None:
        solver = spec["solver"]
        if ((first, replay) != fixed_lanes or receipt["run_spec_sha256"] != digest(first / "run-spec.json")
                or receipt["solver"] != solver
                or (solver["name"], solver["substeps_per_observation_interval"], solver["max_reporter_variation"]) !=
                ("knot_aligned_rk4", SUBSTEPS, MAX_REPORTER_VARIATION)):
            raise ValueError("S09 A3 B07 replay differs from the frozen fixed-step recipe")
    shared = ("run-spec.json", "runtime-lock.json", "summary.json",
              *(f"fold-{fold}.{ext}" for fold in FOLDS for ext in ("json", "metrics.json")))
    if any((first / name).read_bytes() != (replay / name).read_bytes() for name in shared):
        raise ValueError(f"S09 A3 {method} replay protocol, summaries or metrics differ")
    for fold in FOLDS:
        weight = f"{method}.fold-{fold}.pt"
        metrics = read_document(first / f"fold-{fold}.metrics.json")
        if (metrics["fold_nmae"] != receipt["folds"][fold] or not equal_checkpoint(first / weight, replay / weight)):
            raise ValueError(f"S09 A3 {method} independent scores or weights differ in fold {fold}")
    return first, replay, device, receipt_path


def descriptor(acquisition, baseline_sha, fold, held_out):
    return {"task": "A3", "acquisition_manifest": str(acquisition), "baseline_protocol_sha256": baseline_sha,
            "fold": int(fold), "held_out": held_out}


def check_interface(pointer, audit):
    handler = S09Adapter()
    card = handler.task_card(pointer, "A3", VARIANT)
    data = handler.data_card(pointer)
    if (len(card.target_features) != audit["readouts"] or data.counts.samples != audit["wells"] or
            data.counts.paired_cells != sum(audit["paired_cells_by_replicate"].values()) or
            card.event_definitions["target_elapsed_minutes"] is not None):
        raise ValueError("S09 A3 interface does not describe the frozen paired data")
    split = audit["folds"][str(read_document(pointer)["fold"])]
    for partition in ("train", "test"):
        request, target = next(handler.examples(pointer, "A3", VARIANT, partition))
        allowed = split["training"] if partition == "train" else (split["held_out"],)
        if (len(request.observations) != audit["prefix_frames"] or
                target.independent_unit_id not in allowed or target.pair_id != request.example_id or
                request.target_features != card.target_features or request.targets_at[0] <= request.origin or
                request.background or request.actions):
            raise ValueError("S09 A3 example leaks held-out group or target information")


def rescore(first, method, device, baseline, source, groups):
    registry = Registry.load()
    names = [row[0] for row in source["marker_columns"]]
    errors = {}
    for fold, assignment in source["splits"].items():
        training = [groups[name] for name, role in assignment.items() if role == "train"]
        held_out, = (groups[name] for name, role in assignment.items() if role == "test")
        _, _, query, truth, normalization = prepare_fold(training, held_out, device)
        checkpoint = torch.load(first / f"{method}.fold-{fold}.pt", map_location="cpu", weights_only=True)
        if (checkpoint["method"], checkpoint["fold"], checkpoint["normalization"]) != (method, int(fold), normalization):
            raise ValueError(f"S09 A3 checkpoint differs from the fitted scale in {method} fold {fold}")
        model = PairedEndpoint(registry, method, len(names)).to(device).eval()
        model.load_state_dict(checkpoint["state_dict"])
        actual = score_endpoints(model, query, truth, held_out.wells)
        metrics = read_document(first / f"fold-{fold}.metrics.json")
        reference = read_document(baseline / f"fold-{fold}.metrics.json")
        counts = torch.isfinite(truth).sum(dim=0).tolist()
        if (held_out.id != metrics["held_out"] or held_out.id != reference["held_out"] or
                counts != [reference["markers"][name]["test_pairs"] for name in names] or
                counts != [metrics["scored_pairs"][name] for name in names] or
                not all(isclose(score, metrics["readout_nmae"][name], abs_tol=1e-11, rel_tol=1e-10)
                        for name, score in zip(names, actual, strict=True)) or
                not isclose(mean(actual), metrics["fold_nmae"][method], abs_tol=1e-11, rel_tol=1e-10)):
            raise ValueError(f"S09 A3 H100 re-scoring differs in {method} fold {fold}")
        errors[fold] = max(abs(score - metrics["readout_nmae"][name]) for name, score in zip(names, actual, strict=True))
        print(f"Re-scored S09 A3 {method} fold {fold} on H100 with all {len(names)} paired readouts", flush=True)
    return errors


def check_fold_interfaces(pilot, acquisition, baseline_sha, audit):
    with TemporaryDirectory(prefix=".s09-a3-interface-", dir=pilot) as tmp:
        for fold in FOLDS:
            pointer = Path(tmp) / f"fold-{fold}.json"
            write_json(pointer, descriptor(acquisition, baseline_sha, fold, audit["folds"][fold]["held_out"]))
            check_interface(pointer, audit)


def publish_lanes(pilot, output, method, lanes, acquisition, baseline_sha, audit):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".s09-a3-formal-", dir=pilot) as tmp:
        pending = []
        for lane in reversed(lanes):
            staged = Path(tmp) / lane.name
            staged.mkdir()
            for name in ("run-spec.json", "runtime-lock.json", "summary.json"):
                copyfile(lane / name, staged / name)
            for fold in FOLDS:
                write_json(staged / f"fold-{fold}.json",
                           descriptor(acquisition, baseline_sha, fold, audit["folds"][fold]["held_out"]))
                for name in (f"fold-{fold}.metrics.json", f"{method}.fold-{fold}.pt"):
                    copyfile(lane / name, staged / name)
            destination = output / lane.name
            if destination.exists():
                if ({p.name for p in staged.iterdir()} != {p.name for p in destination.iterdir()} or
                        any(digest(p) != digest(destination / p.name) for p in staged.iterdir())):
                    raise ValueError(f"Saved formal S09 A3 results differ at {destination}")
            else:
                pending.append((staged, destination))
        for staged, destination in pending:
            staged.rename(destination)


def publish(store):
    payload = store / "payload"
    baseline, source, groups, _, _ = paired_source(store)
    baseline_sha = digest(baseline / "run-spec.json")
    pilot, output = payload / "pilot-runs/S09", payload / "runs/S09"
    acquisition = payload / "data/manifests/S09.json"
    audit_path = acquisition.with_name("S09.A3-source-audit.json")
    audit = read_document(audit_path)
    evidence = {method: checked_evidence(pilot, method, baseline, source) for method in METHODS}
    check_fold_interfaces(pilot, acquisition, baseline_sha, audit)
    errors = {method: rescore(first, method, device, baseline, source, groups)
              for method, (first, _, device, _) in evidence.items()}
    for method, (first, replay, _, _) in evidence.items():
        publish_lanes(pilot, output, method, (first, replay), acquisition, baseline_sha, audit)
    write_json(output / "a3-acceptance.json", {
        "source": "S09", "task": "A3", "variant": VARIANT, "conversion": CONVERSION, "status": "h100_paired_adapter_verified",
        "scope": "Three cancer-cohort replicate MAT members and author-selected protein readouts",
        "source_audit_sha256": digest(audit_path), "baseline_protocol_sha256": baseline_sha,
        "prefix_frames": audit["prefix_frames"], "wells": audit["wells"], "readouts": audit["readouts"],
        "paired_cells": sum(audit["paired_cells_by_replicate"].values()), "folds": audit["folds"],
        "h100_independent_replay": list(METHODS), "h100_rescore_max_readout_delta": errors,
        "method_receipt_sha256": {method: digest(values[3]) for method, values in evidence.items()},
    }, freeze=True)
    print("Verified and indexed S09 A3 B03 and B05 on all three held-out replicates", flush=True)


def publish_fixed_b07(store):
    pilot, primary, replay = fixed_paths(store)
    if not (pilot / "A3.B07-fixed-h100-verification.json").is_file():
        raise ValueError("S09 A3 fixed-step B07 requires the completed three-fold replay receipt")
    payload = store / "payload"
    output = payload / "runs/S09"
    acquisition = payload / "data/manifests/S09.json"
    audit_path = acquisition.with_name("S09.A3-source-audit.json")
    audit = read_document(audit_path)
    baseline, source, groups, _, _ = paired_source(store)
    baseline_sha = digest(baseline / "run-spec.json")
    prior_path = output / "a3-acceptance.json"
    prior = read_document(prior_path)
    if (prior["baseline_protocol_sha256"], prior["source_audit_sha256"], prior["folds"]) != (
            baseline_sha, digest(audit_path), audit["folds"]):
        raise ValueError("S09 A3 B07 source differs from the existing paired benchmark")
    first, repeated, _, receipt = checked_evidence(pilot, "B07", baseline, source, fixed_lanes=(primary, replay))
    check_fold_interfaces(pilot, acquisition, baseline_sha, audit)
    review = review_fixed_primary(store, paired_data=(baseline, source, groups))
    costs = training_cost(pilot / "cci-a3-b07-fixed-h100.log", primary.name, replay=True)
    if any(costs[fold]["optimizer_updates"] != review["folds"][fold]["optimizer_updates"] for fold in FOLDS):
        raise ValueError("S09 A3 B07 replay has a different update budget")
    publish_lanes(pilot, output, "B07", (first, repeated), acquisition, baseline_sha, audit)
    write_json(output / "a3-b07-fixed-acceptance.json", {
        **review, "status": "h100_paired_adapter_verified", "conversion": CONVERSION,
        "source_audit_sha256": digest(audit_path), "original_a3_acceptance_sha256": digest(prior_path),
        "method_receipt_sha256": digest(receipt), "h100_independent_replay": ["B07"],
        "primary": first.name, "replay": repeated.name, "independent_replay_training": costs,
        "independent_replay_training_seconds": sum(row["training_seconds"] for row in costs.values()),
    }, freeze=True)
    print("Verified and indexed S09 A3 fixed-step B07 on all three held-out replicates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--fixed-b07", action="store_true", help="publish the independently replayed fixed-step B07 adaptation")
    args = parser.parse_args()
    store = args.store.resolve()
    with (store / "payload/pilot-runs/S09/.formal-a3-publish.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        (publish_fixed_b07 if args.fixed_b07 else publish)(store)


if __name__ == "__main__":
    main()
