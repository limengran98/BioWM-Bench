"""Score and register the frozen M05 B06 origin-frame reveal on CCI H100."""

import argparse
from dataclasses import replace
import fcntl
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch

from biowm import m05_a4 as a4
from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_forecast import HISTORY, HORIZON
from biowm.prefix_models import load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from scripts import run_s06_a4
from scripts.run_acp_h100 import frozen_source_file


METHOD = "B06"
FOLDS = ("1", "2")
LANES = ("primary", "replay")


def freeze(payload, baseline, fits, spec, frame):
    primary, replay = fits
    plan = read_document(primary / "run-spec.json")
    baseline_hash = digest(baseline / "run-spec.json")
    binding = ("file_sha256", "splits", "frame_minutes", "history_frames", "horizon_frames", "features",
               "stride_frames", "observation_rule", "visible_action_channels", "visible_context_keys")
    if (tuple(plan[key] for key in ("source", "task", "variant", "methods")) != ("M05", "A1", spec["variant"], [METHOD])
            or plan["baseline_protocol_sha256"] != baseline_hash or any(plan[key] != spec[key] for key in binding)
            or set(spec["splits"]) != set(FOLDS)):
        raise ValueError("M05 A4 requires the established A1 acquisition and observation protocol")
    for name, expected in plan["source_code_sha256"].items():
        frozen_source_file(name, expected, payload.parent)
    if any((primary / name).read_bytes() != (replay / name).read_bytes()
           for name in ("run-spec.json", "runtime-lock.json", "summary.json")):
        raise ValueError("The M05 A1 fit binding differs on independent replay")
    weights, metrics, references = {}, {}, {}
    for fold in FOLDS:
        name = f"fold-{fold}"
        weight, metric = f"{METHOD}.{name}.pt", f"{METHOD}.{name}.metrics.json"
        if (any((folder / f"{name}.json").read_bytes() != (baseline / f"{name}.json").read_bytes() for folder in fits)
                or (primary / metric).read_bytes() != (replay / metric).read_bytes()
                or not equal_checkpoint(primary / weight, replay / weight)):
            raise ValueError(f"M05 A1 weights, metrics or acquisition membership differ on fold {fold}")
        weights[fold] = {lane: digest(folder / weight) for lane, folder in zip(LANES, fits, strict=True)}
        metrics[fold] = digest(primary / metric)
        references[fold] = digest(baseline / f"{name}.metrics.json")
    modules = ("m05_benchmark.py", "prefix_forecast.py", "prefix_models.py", "s02_observation_update.py",
               "s04_a4.py", "trajectory_models.py")
    adapter_path = Path(a4.__file__)
    code = (Path(__file__), Path(run_s06_a4.__file__), adapter_path, *(adapter_path.with_name(name) for name in modules))
    return {"source": "M05", "task": "A4", "variant": a4.VARIANT, "conversion": a4.CONVERSION, "methods": [METHOD],
            "baseline_protocol_sha256": baseline_hash, "a1_fit_protocol_sha256": digest(primary / "run-spec.json"),
            "splits": spec["splits"], "history_frames": HISTORY, "horizon_frames": HORIZON, "reveal_minutes": frame,
            "checkpoint_sha256": weights, "a1_metric_sha256": metrics, "a1_reference_sha256": references,
            "scoring_code_sha256": {file.name: digest(file) for file in code},
            "reference_a1_comparison_epsilon": torch.finfo(torch.float32).eps}


def history_counts(groups):
    results = {}
    for group in groups:
        counts = {"scored_windows": 0, "hidden_no_previous_observation": 0}
        for start in group.starts:
            origin = start + HISTORY - 1
            measured = np.isfinite(group.values[:, origin + 1:origin + 1 + HORIZON]).any(axis=(1, 2))
            previous = np.isfinite(group.values[:, start:origin]).any(axis=(1, 2))
            eligible = group.eligible(start) & measured
            counts["scored_windows"] += int(eligible.sum())
            counts["hidden_no_previous_observation"] += int((eligible & ~previous).sum())
        results[group.id] = counts
    return results


def register(runs, baseline, fits, candidate, runtime, plan, folds):
    dataset = a4.adapter()
    with TemporaryDirectory(prefix=".m05-a4-", dir=runs) as work:
        stage = Path(work)
        for lane, fit in zip(LANES, fits, strict=True):
            for method in (METHOD, "persistence"):
                suffix = "" if lane == "primary" else "-replay"
                folder = stage / f"a4-origin-frame-{method}-h100-v1{suffix}"
                folder.mkdir()
                write_json(folder / "run-spec.json", {**plan, "methods": [method]})
                write_json(folder / "runtime-lock.json", runtime)
                for fold in FOLDS:
                    descriptor = folder / f"fold-{fold}.json"
                    write_json(descriptor, {"source": "M05", "task": "A4", "variant": a4.VARIANT, "fold": int(fold),
                               "a1_fold": str(baseline / descriptor.name)})
                    if lane == "primary" and method == METHOD:
                        hidden, revealed, truth = next(dataset.paired_examples(descriptor, "test"))
                        if (replace(revealed, observations=hidden.observations) != hidden or truth.targets_at != revealed.targets_at
                                or truth.independent_unit_id != folds[fold]["acquisition"]
                                or len(revealed.observations) != len(hidden.observations) + 1):
                            raise ValueError(f"M05 fold {fold} does not expose the same origin and held-out target")
                    metrics = f"fold-{fold}.metrics.json"
                    copyfile(candidate / lane / metrics, folder / metrics)
                    if method == METHOD:
                        weight = f"{METHOD}.fold-{fold}.pt"
                        copyfile(fit / weight, folder / weight)
                        if digest(folder / weight) != plan["checkpoint_sha256"][fold][lane]:
                            raise ValueError(f"M05 checkpoint changed during A4 registration for fold {fold}")
                write_json(folder / "summary.json", {"source": "M05", "task": "A4", "variant": a4.VARIANT, "methods": [method],
                           "folds": {fold: {method: row["fold_update_gain"][method]} for fold, row in folds.items()}})
        folders = tuple(stage.iterdir())
        for folder in folders:
            target = runs / folder.name
            if target.exists() and ({item.name for item in target.iterdir()} != {item.name for item in folder.iterdir()}
                                    or any(digest(item) != digest(target / item.name) for item in folder.iterdir())):
                raise ValueError(f"M05 registered evidence differs at {target}")
        for folder in folders:
            if not (runs / folder.name).exists():
                folder.rename(runs / folder.name)


def run(payload):
    runs = payload / "runs/M05"
    baseline = runs / "a1-figure1e-v1"
    primary = runs / "a1-figure1e-B06-h100-v1"
    fits = primary, primary.with_name(f"{primary.name}-replay")
    registry = Registry.load()
    spec, groups, _, frame = load_frozen(registry, baseline, payload / "data/manifests/M05.json")
    plan = freeze(payload, baseline, fits, spec, frame)
    device, runtime = runtime_lock(METHOD, "cuda")
    if runtime != read_document(primary / "runtime-lock.json"):
        raise ValueError("M05 requires the frozen deterministic H100 environment")
    cohort = history_counts(groups)
    candidate = payload / "pilot-runs/M05/a4-origin-frame-b06-h100-v1"
    candidate.mkdir(exist_ok=True, parents=True)
    with (candidate / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(candidate / "run-spec.json", plan, freeze=True)
        write_json(candidate / "runtime-lock.json", runtime, freeze=True)
        folds = {}
        for fold in FOLDS:
            scores = []
            for lane, fit in zip(LANES, fits, strict=True):
                folder = candidate / lane
                folder.mkdir(exist_ok=True)
                metric = folder / f"fold-{fold}.metrics.json"
                if not metric.is_file():
                    row = run_s06_a4.score_fold(fold, fit, baseline, plan, lane, groups, frame, device, registry)
                    acquisition, = row["acquisition_scores"]
                    if row["scored_windows"] != cohort[acquisition]["scored_windows"]:
                        raise ValueError(f"M05 fold {fold} changed the matched A1 eligibility")
                    write_json(metric, {**row, "acquisition": acquisition, **cohort[acquisition]}, freeze=True)
                scores.append(metric.read_bytes())
                print(f"M05 A4 B06 {lane} fold {fold}", flush=True)
            if scores[0] != scores[1]:
                raise ValueError(f"M05 independent A4 scores differ for fold {fold}")
            folds[fold] = json.loads(scores[0])
        register(runs, baseline, fits, candidate, runtime, plan, folds)
        gains = [row["scores"]["persistence"]["updated"] - row["scores"][METHOD]["updated"] for row in folds.values()]
        write_json(runs / "a4-b06-acceptance.json", {"source": "M05", "task": "A4", "variant": a4.VARIANT, "method": METHOD,
                   "status": "h100_observation_update_replays_verified", "run_spec_sha256": digest(candidate / "run-spec.json"),
                   "scored_windows": sum(row["scored_windows"] for row in folds.values()), "folds": folds,
                   "updated_persistence_minus_model": {"mean": mean(gains), "sample_sd": stdev(gains),
                                                       "wins": sum(value > 0 for value in gains)}}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    run(parser.parse_args().payload.resolve())


if __name__ == "__main__":
    main()
