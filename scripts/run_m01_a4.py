"""Score the M01 origin reveal on the six frozen acquisition folds."""

import argparse
from dataclasses import replace
import fcntl
from math import isclose
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import traceback

import numpy as np
import torch

from biowm import a4_missing_methods, m01_a4, m01_benchmark
from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_forecast import HISTORY, HORIZON, normalization
from biowm.prefix_models import load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s04_a4 import COUNTS, score_views
from scripts import run_grouped_a4_followup, run_s06_a4


METHODS = ("B01", "B02", "B03", "B04", "B05", "B06")
LANES = a4_missing_methods.LANES


def persistence_folds(root, baseline, groups, plan, device, runtime):
    reference = root / "persistence"
    reference.mkdir(exist_ok=True)
    write_json(reference / "run-spec.json", {**plan, "methods": ["persistence"]}, freeze=True)
    write_json(reference / "runtime-lock.json", runtime, freeze=True)
    folds = {}
    for fold, split in plan["splits"].items():
        name = f"fold-{fold}.metrics.json"
        truth = baseline / name
        if digest(truth) != plan["a1_reference_sha256"][fold]:
            raise ValueError(f"M01 A1 persistence changed on fold {fold}")
        train = [group for group in groups if split[group.id] == "train"]
        test, = (group for group in groups if split[group.id] == "test")
        expected = read_document(truth)
        if (expected["fold"], expected["held_out"]) != (int(fold), test.id):
            raise ValueError(f"M01 A1 persistence has a different acquisition on fold {fold}")
        center, scale = normalization(train)
        eligible = observed = 0
        for start in test.starts:
            values = test.values[:, start:start + HISTORY + HORIZON, 0]
            scored = test.eligible(start) & np.isfinite(values[:, HISTORY:]).any(axis=1)
            eligible += int(scored.sum())
            observed += int((scored & np.isfinite(values[:, HISTORY - 1])).sum())
        for lane in LANES:
            output = reference / lane
            output.mkdir(exist_ok=True)
            metric = output / name
            if not metric.is_file():
                values, revealed, counts = score_views(test, run_s06_a4.persistence, center, scale,
                                                       plan["reveal_minutes"], device, "persistence")
                eps = plan["reference_a1_comparison_epsilon"]
                orig = expected["methods"]["persistence"]
                if (counts["scored_windows"] != eligible or any(counts[key] != expected[key] for key in COUNTS)
                        or any(not isclose(value, orig[key], rel_tol=eps, abs_tol=eps) for key, value in revealed.items())):
                    raise ValueError(f"M01 A4 persistence does not reproduce A1 for {test.id}")
                scores = {"persistence": values}
                write_json(metric, {"fold": int(fold), "acquisition": test.id, **counts,
                           "observed_update_windows": observed, "scores": scores,
                           "acquisition_scores": {test.id: {**counts, "scores": scores}},
                           "fold_update_gain": {"persistence": values["update_gain"]}}, freeze=True)
        primary, replay = (reference / lane / name for lane in LANES)
        if primary.read_bytes() != replay.read_bytes():
            raise ValueError(f"M01 H100 persistence differs on replay fold {fold}")
        folds[fold] = read_document(primary)
    return reference, folds


def register_persistence(runs, baseline, reference, rows):
    dataset = m01_a4.adapter()
    plan = read_document(reference / "run-spec.json")
    with TemporaryDirectory(prefix=".m01-a4-persistence-",dir=runs) as work:
        stage = []
        for lane in LANES:
            suffix = "-replay" if lane == "replay" else ""
            target = Path(work) / f"a4-origin-frame-persistence-h100-v1{suffix}"
            target.mkdir()
            stage.append(target)
            for binding in ("run-spec.json", "runtime-lock.json"):
                copyfile(reference / binding, target / binding)
            for fold, row in rows.items():
                descriptor = target / f"fold-{fold}.json"
                write_json(descriptor, {"task": "A4", "source": "M01", "variant": m01_a4.VARIANT, "fold": int(fold),
                                       "a1_fold": str(baseline / descriptor.name)})
                if lane == "primary":
                    hidden, full, truth = next(dataset.paired_examples(descriptor, "test"))
                    if (replace(full, observations=hidden.observations) != hidden or truth.targets_at != full.targets_at
                            or truth.independent_unit_id != row["acquisition"]
                            or hidden.observations != full.observations[:-1] or full.observations[-1].available_at != full.origin):
                        raise ValueError(f"M01 reveal changes the frozen origin or target on fold {fold}")
                metric = f"fold-{fold}.metrics.json"
                copyfile(reference / lane / metric, target / metric)
            write_json(target / "summary.json", {"source": "M01", "task": "A4", "variant": m01_a4.VARIANT,
                       "methods": plan["methods"], "folds": {key: row["fold_update_gain"] for key, row in rows.items()}})
        for target in stage:
            output = runs / target.name
            if output.exists() and ({item.name for item in output.iterdir()} != {item.name for item in target.iterdir()}
                                    or any(digest(item) != digest(output / item.name) for item in target.iterdir())):
                raise ValueError(f"Saved M01 persistence evidence differs at {output}")
        for target in stage:
            if not (runs / target.name).exists():
                target.rename(runs / target.name)
    proof = runs / "a4-persistence-verification.json"
    write_json(proof, {"source": "M01", "task": "A4", "method": "persistence", "variant": m01_a4.VARIANT,
                      "status": "h100_observation_update_replays_verified",
                      "run_spec_sha256": digest(reference / "run-spec.json"), "folds": rows,
                      "scored_windows": sum(row["scored_windows"] for row in rows.values()),
                      "observed_update_windows": sum(row["observed_update_windows"] for row in rows.values())}, freeze=True)
    return proof


def fit_plan(method, baseline, reference, proof, common):
    primary = baseline if method == "B01" else baseline.with_name(f"a1-sfp1-{method}-h100-v1")
    replay = primary.with_name(f"{primary.name}-replay")
    fit = read_document(primary / "run-spec.json")
    original = read_document(baseline / "run-spec.json")
    binding = ("source", "variant", "task", "file_sha256", "splits", "history_frames", "horizon_frames",
               "nominal_frame_minutes", "stride_frames", "visible_action_channels", "visible_context_keys", "observation_rule")
    if (any(fit[key] != original[key] for key in binding) or method not in fit["methods"]
            or (method != "B01" and fit["baseline_protocol_sha256"] != common["baseline_protocol_sha256"])):
        raise ValueError(f"M01 {method} has a different A1 fitting protocol")
    same = ["run-spec.json", "runtime-lock.json", "summary.json"]
    weights = {lane: {} for lane in LANES}
    scores, refs = {}, {}
    for fold in common["splits"]:
        name = f"fold-{fold}.metrics.json"
        metric, weight = run_grouped_a4_followup.metric_name(method, fold), f"{method}.fold-{fold}.pt"
        descriptor = f"fold-{fold}.json"
        same.extend((metric, descriptor))
        if ((primary / descriptor).read_bytes() != (baseline / descriptor).read_bytes()
                or not equal_checkpoint(primary / weight, replay / weight)):
            raise ValueError(f"M01 {method} A1 checkpoint or held-out membership differs on fold {fold}")
        for lane, folder in zip(LANES, (primary, replay), strict=True):
            weights[lane][fold] = digest(folder / weight)
        scores[fold] = digest(primary / metric)
        refs[fold] = digest(reference / "primary" / name)
    if any((primary / name).read_bytes() != (replay / name).read_bytes() for name in same):
        raise ValueError(f"M01 {method} does not have identical A1 replay evidence")
    previous = read_document(primary / "runtime-lock.json")
    device, runtime = runtime_lock(method, "cuda")
    if (method == "B01" and (previous["device"] != "cpu" or any(
            runtime[key] != previous[key] for key in ("python", "packages", "torch_threads")))) or (method != "B01" and runtime != previous):
        raise ValueError(f"M01 {method} scoring must use the frozen H100 runtime")
    plan = {**common, "methods": [method], "checkpoint_sha256": weights, "a1_metrics_sha256": scores,
            "a1_fitting_device": previous["device"], "a1_fit_spec_sha256": digest(primary / "run-spec.json"),
            "a1_source_code_sha256": fit.get("source_code_sha256", {}),
            "reference_receipt_sha256": digest(proof), "reference_fold_sha256": refs}
    return (primary, replay), device, runtime, plan


def score_method(payload, root, baseline, groups, registry, common, reference, rows, proof, method):
    fits, device, lock, plan = fit_plan(method, baseline, reference, proof, common)
    candidate = root / method
    candidate.mkdir(exist_ok=True)
    write_json(candidate / "run-spec.json", plan, freeze=True)
    for lane, fit in zip(LANES, fits, strict=True):
        output = candidate / lane
        output.mkdir(exist_ok=True)
        write_json(output / "runtime-lock.json", lock, freeze=True)
        total = {}
        for fold, split in plan["splits"].items():
            name = f"fold-{fold}.metrics.json"
            expected = fit / run_grouped_a4_followup.metric_name(method, fold)
            checkpoint = fit / f"{method}.fold-{fold}.pt"
            if (digest(expected) != plan["a1_metrics_sha256"][fold]
                    or digest(checkpoint) != plan["checkpoint_sha256"][lane][fold]
                    or digest(reference / lane / name) != plan["reference_fold_sha256"][fold]
                    or read_document(reference / lane / name) != rows[fold]):
                raise ValueError(f"M01 {method} frozen A1 or A4 evidence changed on fold {fold}")
            metric = output / name
            if not metric.is_file():
                train = [group for group in groups if split[group.id] == "train"]
                test = [group for group in groups if split[group.id] == "test"]
                original = read_document(expected)
                if method == "B01":
                    if (original["fold"], original["held_out"]) != (int(fold), test[0].id):
                        raise ValueError(f"M01 B01 has a different A1 fold {fold}")
                    original = {"acquisition_scores": {original["held_out"]: original}}
                row = run_grouped_a4_followup.score_fold("M01", method, fold, fit, train, test, rows[fold],
                                                         original, plan["reveal_minutes"], device, registry)
                write_json(metric, row, freeze=True)
            total[fold] = read_document(metric)["fold_update_gain"]
        write_json(output / "summary.json", {"source": "M01", "task": "A4", "variant": m01_a4.VARIANT,
                   "methods": [method], "folds": total}, freeze=True)
        print(f"M01 A4 {method} {lane} on {lock['cuda']['device_name']}", flush=True)
    a4_missing_methods.publish(payload, candidate, baseline.parent, baseline, fits, plan, "M01", method, "a4-origin-frame")


def run(payload, methods):
    runs = payload / "runs/M01"
    baseline = runs / "a1-sfp1-v1"
    registry = Registry.load()
    spec, groups, assignments, frame = load_frozen(registry, baseline, payload / "data/manifests/M01.json")
    splits = {str(n): assignments[key] for n, key in enumerate(m01_benchmark.REPLICATES, start=1)}
    adapter = Path(m01_a4.__file__)
    modules = ("m01_benchmark.py", "prefix_models.py", "prefix_forecast.py", "trajectory_models.py", "s04_a4.py",
               "s02_observation_update.py", "a4_missing_methods.py")
    code = (Path(__file__), Path(run_grouped_a4_followup.__file__), Path(run_s06_a4.__file__), adapter,
            *(adapter.with_name(name) for name in modules))
    common = {"source": "M01", "task": "A4", "variant": m01_a4.VARIANT, "conversion": m01_a4.CONVERSION,
              "reveal_minutes": frame, "splits": splits, "a1_named_splits": assignments,
              "history_frames": spec["history_frames"], "horizon_frames": spec["horizon_frames"],
              "baseline_protocol_sha256": digest(baseline / "run-spec.json"),
              "a1_reference_sha256": {fold: digest(baseline / f"fold-{fold}.metrics.json") for fold in splits},
              "scoring_code_sha256": {path.name: digest(path) for path in code},
              "reference_a1_comparison_epsilon": torch.finfo(torch.float32).eps}
    root = payload / "pilot-runs/M01/a4-origin-frame-h100-v1"
    root.mkdir(parents=True, exist_ok=True)
    failed = False
    with (root / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        device, runtime = runtime_lock("persistence", "cuda")
        reference, rows = persistence_folds(root, baseline, groups, common, device, runtime)
        proof = register_persistence(runs, baseline, reference, rows)
        print(f"M01 A4 persistence verified on {runtime['cuda']['device_name']}", flush=True)
        for method in methods:
            try:
                score_method(payload, root, baseline, groups, registry, common, reference, rows, proof, method)
            except (OSError, ValueError, RuntimeError):
                traceback.print_exc()
                failed = True
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    return run(args.payload.resolve(), tuple(dict.fromkeys(args.methods)))


if __name__ == "__main__":
    raise SystemExit(main())
