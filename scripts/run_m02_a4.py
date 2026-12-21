"""Score M02's frozen observation-only A1 fits with paired origin visibility."""

import argparse
from dataclasses import replace
import fcntl
from math import isclose
from pathlib import Path
from shutil import copyfile
from statistics import mean
from tempfile import TemporaryDirectory
import traceback

import torch

from biowm import a4_missing_methods, m02_a4
from biowm.bergen_benchmark import EPOCHS, SEED, write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_forecast import normalization
from biowm.prefix_models import BATCH_SIZE, load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import paired
from biowm.s04_a4 import COUNTS, score_views
from scripts import run_grouped_a4_followup, run_m05_a4, run_s06_a4


SOURCE = "M02"
METHODS = ("B01", "B02", "B03", "B04", "B05", "B06", "B08")
LANES = a4_missing_methods.LANES


def persistence(root, baseline, groups, common):
    baseline_replay = baseline.with_name(f"{baseline.name}-replay")
    names = ("run-spec.json", "summary.json", "runtime-lock.json",
             *(f"fold-{fold}.metrics.json" for fold in common["splits"]))
    if any((baseline / name).read_bytes() != (baseline_replay / name).read_bytes() for name in names):
        raise ValueError("M02 A1 persistence must have an independent replay")
    device, runtime = runtime_lock("persistence", "cuda")
    history = run_m05_a4.history_counts(groups)
    ref = root / "persistence"
    ref.mkdir(exist_ok=True)
    write_json(ref / "run-spec.json", {**common, "methods": ["persistence"]}, freeze=True)
    write_json(ref / "runtime-lock.json", runtime, freeze=True)
    results = {}
    for fold, assignment in common["splits"].items():
        name = f"fold-{fold}.metrics.json"
        previous = baseline / name
        if digest(previous) != common["a1_reference_sha256"][fold]:
            raise ValueError(f"M02 A1 persistence changed on fold {fold}")
        expected = read_document(previous)["acquisition_scores"]
        train = [group for group in groups if assignment[group.id] == "train"]
        test = [group for group in groups if assignment[group.id] == "test"]
        if {group.id for group in test} != set(expected):
            raise ValueError(f"M02 A1 persistence has different acquisition membership on fold {fold}")
        center, scale = normalization(train)
        for lane in LANES:
            output = ref / lane
            output.mkdir(exist_ok=True)
            metric = output / name
            if not metric.is_file():
                rows = {}
                print(f"M02 A4 persistence {lane} fold {fold} on {runtime['cuda']['device_name']}", flush=True)
                for group in test:
                    values, revealed, counts = score_views(group, run_s06_a4.persistence, center, scale,
                                                           common["reveal_minutes"], device, "persistence")
                    orig = expected[group.id]
                    eps = common["reference_a1_comparison_epsilon"]
                    if (counts["scored_windows"] != history[group.id]["scored_windows"]
                            or any(counts[key] != orig[key] for key in COUNTS)
                            or any(not isclose(value, orig["methods"]["persistence"][metric], rel_tol=eps, abs_tol=eps)
                                   for metric, value in revealed.items())):
                        raise ValueError(f"M02 persistence did not reproduce A1 on acquisition {group.id}")
                    rows[group.id] = {**counts, "scores": {"persistence": values},
                                      "hidden_no_previous_observation": history[group.id]["hidden_no_previous_observation"]}
                score = paired(*(mean(row["scores"]["persistence"][view] for row in rows.values())
                                 for view in ("frozen", "updated")))
                write_json(metric, {"fold": int(fold), "acquisition_scores": rows, "scores": {"persistence": score},
                           "scored_windows": sum(row["scored_windows"] for row in rows.values()),
                           "hidden_no_previous_observation": sum(row["hidden_no_previous_observation"] for row in rows.values()),
                           "fold_update_gain": {"persistence": score["update_gain"]}}, freeze=True)
        first, replay = (ref / lane / name for lane in LANES)
        if first.read_bytes() != replay.read_bytes():
            raise ValueError(f"M02 H100 persistence differs on replay fold {fold}")
        results[fold] = read_document(first)
    return ref, results


def register_reference(runs, baseline, ref, rows):
    adapter = m02_a4.adapter()
    plan = read_document(ref / "run-spec.json")
    with TemporaryDirectory(prefix=".m02-a4-ref-", dir=runs) as work:
        stage = []
        for lane in LANES:
            suffix = "-replay" if lane == "replay" else ""
            folder = Path(work) / f"a4-origin-frame-persistence-h100-v1{suffix}"
            folder.mkdir()
            stage.append(folder)
            for name in ("run-spec.json", "runtime-lock.json"):
                copyfile(ref / name, folder / name)
            for fold, row in rows.items():
                descriptor = folder / f"fold-{fold}.json"
                write_json(descriptor, {"source": SOURCE, "task": "A4", "variant": m02_a4.VARIANT, "fold": int(fold),
                                       "a1_fold": str(baseline / descriptor.name)})
                if lane == "primary":
                    hidden, full, truth = next(adapter.paired_examples(descriptor, "test"))
                    if (replace(full, observations=hidden.observations) != hidden or truth.targets_at != full.targets_at
                            or truth.independent_unit_id not in row["acquisition_scores"]
                            or hidden.observations != full.observations[:-1] or full.observations[-1].available_at != full.origin):
                        raise ValueError(f"M02 scored windows differ beyond the origin measurement on fold {fold}")
                name = f"fold-{fold}.metrics.json"
                copyfile(ref / lane / name, folder / name)
            write_json(folder / "summary.json", {"source": SOURCE, "task": "A4", "variant": m02_a4.VARIANT,
                       "methods": plan["methods"], "folds": {fold: row["fold_update_gain"] for fold, row in rows.items()}})
        for folder in stage:
            final = runs / folder.name
            if final.exists() and ({file.name for file in final.iterdir()} != {file.name for file in folder.iterdir()}
                                   or any(digest(file) != digest(final / file.name) for file in folder.iterdir())):
                raise ValueError(f"M02 reference evidence differs at {final}")
        for folder in stage:
            if not (runs / folder.name).exists():
                folder.rename(runs / folder.name)
    proof = runs / "a4-persistence-verification.json"
    write_json(proof, {"source": SOURCE, "task": "A4", "method": "persistence", "variant": m02_a4.VARIANT,
                      "status": "h100_observation_update_replays_verified", "run_spec_sha256": digest(ref / "run-spec.json"),
                      "scored_windows": sum(row["scored_windows"] for row in rows.values()),
                      "hidden_no_previous_observation": sum(row["hidden_no_previous_observation"] for row in rows.values()),
                      "folds": rows}, freeze=True)
    return proof


def bind_fit(method, baseline, common, ref, proof):
    version = 2 if method == "B04" else 1
    first = baseline if method == "B01" else baseline.with_name(f"a1-moma-{method}-h100-v{version}")
    replay = first.with_name(f"{first.name}-replay")
    old, fit = (read_document(p / "run-spec.json") for p in (baseline, first))
    fields = ("source", "task", "variant", "file_sha256", "splits", "frame_minutes", "history_frames", "horizon_frames",
              "visible_action_channels", "visible_context_keys", "observation_rule", "stride_frames")
    if (any(old[key] != fit[key] for key in fields) or method not in fit["methods"]
            or (method != "B01" and fit["baseline_protocol_sha256"] != common["baseline_protocol_sha256"])):
        raise ValueError(f"M02 {method} does not share the frozen A1 plan")
    if method == "B08" and tuple(fit["training"][key] for key in ("seed", "batch_size", "epochs")) != (SEED, BATCH_SIZE, EPOCHS):
        raise ValueError("M02 B08 timing and RNG must follow the frozen fit")
    weights = {lane: {} for lane in LANES}
    metrics, references = {}, {}
    names = ["run-spec.json", "runtime-lock.json", "summary.json"]
    for fold in common["splits"]:
        descriptor = f"fold-{fold}.json"
        metric = run_grouped_a4_followup.metric_name(method, fold)
        weight = f"{method}.fold-{fold}.pt"
        names.extend((descriptor, metric))
        if ((first / descriptor).read_bytes() != (baseline / descriptor).read_bytes()
                or not equal_checkpoint(first / weight, replay / weight)):
            raise ValueError(f"M02 {method} A1 model or held-out membership differs on fold {fold}")
        for lane, run in zip(LANES, (first, replay), strict=True):
            weights[lane][fold] = digest(run / weight)
        metrics[fold] = digest(first / metric)
        references[fold] = digest(ref / "primary" / f"fold-{fold}.metrics.json")
    if any((first / name).read_bytes() != (replay / name).read_bytes() for name in names):
        raise ValueError(f"M02 {method} A1 first and replay records differ")
    old_runtime = read_document(first / "runtime-lock.json")
    device, runtime = runtime_lock(method, "cuda")
    if (method == "B01" and (old_runtime["device"] != "cpu" or any(
            runtime[key] != old_runtime[key] for key in ("packages", "python", "torch_threads")))) or (
            method != "B01" and runtime != old_runtime):
        raise ValueError(f"M02 {method} requires the pinned A1 environment")
    plan = {**common, "methods": [method], "a1_fitting_device": old_runtime["device"],
            "a1_fit_spec_sha256": digest(first / "run-spec.json"), "a1_source_code_sha256": fit.get("source_code_sha256", {}),
            "a1_metrics_sha256": metrics, "checkpoint_sha256": weights, "reference_receipt_sha256": digest(proof),
            "reference_fold_sha256": references, "rng_policy": "Shared evaluation draws restored from A1." if method == "B08" else "Deterministic"}
    return (first, replay), device, runtime, plan


def score_method(payload, root, baseline, groups, registry, common, ref, rows, proof, method):
    fits, device, runtime, plan = bind_fit(method, baseline, common, ref, proof)
    candidate = root / method
    candidate.mkdir(exist_ok=True)
    write_json(candidate / "run-spec.json", plan, freeze=True)
    for lane, run in zip(LANES, fits, strict=True):
        output = candidate / lane
        output.mkdir(exist_ok=True)
        write_json(output / "runtime-lock.json", runtime, freeze=True)
        totals = {}
        for fold, split in plan["splits"].items():
            name = f"fold-{fold}.metrics.json"
            a1_metric = run / run_grouped_a4_followup.metric_name(method, fold)
            comparator = ref / lane / name
            if (digest(a1_metric) != plan["a1_metrics_sha256"][fold]
                    or digest(run / f"{method}.fold-{fold}.pt") != plan["checkpoint_sha256"][lane][fold]
                    or digest(comparator) != plan["reference_fold_sha256"][fold] or read_document(comparator) != rows[fold]):
                raise ValueError(f"M02 {method} frozen evidence changed on fold {fold}")
            output_file = output / name
            if not output_file.is_file():
                print(f"M02 A4 {method} {lane} fold {fold} on {runtime['cuda']['device_name']}", flush=True)
                train = [group for group in groups if split[group.id] == "train"]
                test = [group for group in groups if split[group.id] == "test"]
                record = run_grouped_a4_followup.score_fold(SOURCE, method, fold, run, train, test, rows[fold],
                                                            read_document(a1_metric), plan["reveal_minutes"], device, registry)
                write_json(output_file, record, freeze=True)
            totals[fold] = read_document(output_file)["fold_update_gain"]
        write_json(output / "summary.json", {"source": SOURCE, "task": "A4", "variant": m02_a4.VARIANT,
                   "methods": [method], "folds": totals}, freeze=True)
    a4_missing_methods.publish(payload, candidate, baseline.parent, baseline, fits, plan, SOURCE, method, "a4-origin-frame")


def run(payload, methods):
    runs = payload / "runs/M02"
    baseline = runs / "a1-moma-v1"
    registry = Registry.load()
    spec, groups, splits, frame = load_frozen(registry, baseline, payload / "data/manifests/M02.json")
    adapter = Path(m02_a4.__file__)
    modules = ("prefix_forecast.py", "prefix_models.py", "trajectory_models.py", "grouped_prefix.py",
               "m02_benchmark.py", "s04_a4.py", "a4_missing_methods.py", "m07_b08_a4.py", "s02_observation_update.py")
    code = (Path(__file__), Path(run_grouped_a4_followup.__file__), Path(run_m05_a4.__file__), Path(run_s06_a4.__file__),
            adapter, *(adapter.with_name(name) for name in modules))
    common = {"source": SOURCE, "task": "A4", "variant": m02_a4.VARIANT, "conversion": m02_a4.CONVERSION,
              "history_frames": spec["history_frames"], "horizon_frames": spec["horizon_frames"], "splits": splits,
              "reveal_minutes": frame, "baseline_protocol_sha256": digest(baseline / "run-spec.json"),
              "a1_reference_sha256": {fold: digest(baseline / f"fold-{fold}.metrics.json") for fold in splits},
              "scoring_code_sha256": {p.name: digest(p) for p in code},
              "reference_a1_comparison_epsilon": torch.finfo(torch.float32).eps}
    root = payload / "pilot-runs/M02/a4-origin-frame-h100-v1"
    root.mkdir(parents=True, exist_ok=True)
    failed = False
    with (root / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref, rows = persistence(root, baseline, groups, common)
        proof = register_reference(runs, baseline, ref, rows)
        for method in methods:
            try:
                score_method(payload, root, baseline, groups, registry, common, ref, rows, proof, method)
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
