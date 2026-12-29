"""Score and register the same-origin S07 B06 comparison on CCI H100."""

import argparse
from dataclasses import replace
import fcntl
from importlib import metadata
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch

from biowm import s07_a4_adapter as a4
from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_models import load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from scripts import run_m05_a4, run_s06_a4
from scripts.run_acp_h100 import frozen_source_file


METHOD = "B06"
LANES = run_s06_a4.LANES


def bind_fit(payload, baseline, fits, spec, frame):
    primary, replay = fits
    fit = read_document(primary / "run-spec.json")
    baseline_sha = digest(baseline / "run-spec.json")
    keys = ("file_sha256", "splits", "frame_minutes", "history_frames", "horizon_frames", "features",
            "stride_frames", "observation_rule", "visible_action_channels", "visible_context_keys")
    if ((fit["source"], fit["task"], fit["variant"], fit["methods"]) != ("S07", "A1", spec["variant"], [METHOD])
            or fit["baseline_protocol_sha256"] != baseline_sha or any(fit[key] != spec[key] for key in keys)
            or set(spec["splits"]) != {"1", "2", "3", "4"}):
        raise ValueError("S07 B06 must use the accepted four-date A1 protocol")
    for name, expected in fit["source_code_sha256"].items():
        if name == "prefix_models.py":
            archived = payload.parent / "runtime-cache/s07-prefix-eval/biowm" / name
            if digest(archived) != expected:
                raise ValueError("The archived S07 A1 fitting code changed")
        else:
            frozen_source_file(name, expected, payload.parent)
    same = ["run-spec.json", "runtime-lock.json", "summary.json"]
    weights, metrics, references = {}, {}, {}
    for fold in spec["splits"]:
        descriptor, metric = f"fold-{fold}.json", f"fold-{fold}.metrics.json"
        weight = f"{METHOD}.fold-{fold}.pt"
        same.extend((descriptor, f"{METHOD}.{metric}"))
        if (primary / descriptor).read_bytes() != (baseline / descriptor).read_bytes() or not equal_checkpoint(
                primary / weight, replay / weight):
            raise ValueError(f"S07 A1 checkpoint or held-out membership differs on fold {fold}")
        weights[fold] = {lane: digest(folder / weight) for lane, folder in zip(LANES, fits, strict=True)}
        metrics[fold] = digest(primary / f"{METHOD}.{metric}")
        references[fold] = digest(baseline / metric)
    if any((primary / name).read_bytes() != (replay / name).read_bytes() for name in same):
        raise ValueError("S07 independent A1 records differ")
    adapter = Path(a4.__file__)
    modules = ("s07_benchmark.py", "prefix_forecast.py", "prefix_models.py", "s02_observation_update.py",
               "s04_a4.py", "trajectory_models.py")
    code = (Path(__file__), Path(run_s06_a4.__file__), Path(run_m05_a4.__file__), adapter,
            *(adapter.with_name(name) for name in modules))
    return {"source": "S07", "task": "A4", "variant": a4.VARIANT, "conversion": a4.CONVERSION,
            "methods": [METHOD], "baseline_protocol_sha256": baseline_sha, "reveal_minutes": frame,
            "splits": spec["splits"], "history_frames": spec["history_frames"], "horizon_frames": spec["horizon_frames"],
            "a1_fit_spec_sha256": digest(primary / "run-spec.json"), "a1_source_code_sha256": fit["source_code_sha256"],
            "checkpoint_sha256": weights, "a1_metric_sha256": metrics, "a1_reference_sha256": references,
            "scoring_code_sha256": {path.name: digest(path) for path in code},
            "reference_a1_comparison_epsilon": torch.finfo(torch.float32).eps}


def register(baseline, candidate, fits, plan, runtime, rows):
    dataset = a4.adapter()
    runs = baseline.parent
    with TemporaryDirectory(prefix=".s07-a4-", dir=runs) as workspace:
        staged = []
        for lane, fit in zip(LANES, fits, strict=True):
            for label in (METHOD, "persistence"):
                suffix = "-replay" if lane == "replay" else ""
                folder = Path(workspace) / f"a4-origin-frame-{label}-h100-v1{suffix}"
                folder.mkdir()
                staged.append(folder)
                write_json(folder / "run-spec.json", {**plan, "methods": [label]})
                write_json(folder / "runtime-lock.json", runtime)
                for fold, row in rows.items():
                    descriptor = folder / f"fold-{fold}.json"
                    write_json(descriptor, {"source": "S07", "task": "A4", "variant": a4.VARIANT,
                                           "fold": int(fold), "a1_fold": str(baseline / descriptor.name)})
                    if lane == "primary" and label == METHOD:
                        hidden, full, truth = next(dataset.paired_examples(descriptor, "test"))
                        if (replace(full, observations=hidden.observations) != hidden or truth.targets_at != full.targets_at
                                or truth.independent_unit_id != row["acquisition"] or
                                hidden.observations != full.observations[:-1] or full.observations[-1].available_at != full.origin):
                            raise ValueError(f"S07 A4 requests differ beyond the origin observation on fold {fold}")
                    if label == METHOD:
                        weight = f"{METHOD}.fold-{fold}.pt"
                        copyfile(fit / weight, folder / weight)
                        if digest(folder / weight) != plan["checkpoint_sha256"][fold][lane]:
                            raise ValueError(f"S07 A1 checkpoint changed on fold {fold}")
                    metric = f"fold-{fold}.metrics.json"
                    copyfile(candidate / lane / metric, folder / metric)
                write_json(folder / "summary.json", {"source": "S07", "task": "A4", "variant": a4.VARIANT, "methods": [label],
                           "folds": {fold: {label: row["fold_update_gain"][label]} for fold, row in rows.items()}})
        for folder in staged:
            target = runs / folder.name
            if target.exists() and ({item.name for item in folder.iterdir()} != {item.name for item in target.iterdir()}
                                    or any(digest(item) != digest(target / item.name) for item in folder.iterdir())):
                raise ValueError(f"S07 registered evidence differs at {target}")
        for folder in staged:
            if not (runs / folder.name).exists():
                folder.rename(runs / folder.name)


def run(payload):
    runs = payload / "runs/S07"
    baseline = runs / "a1-measured-prefix-v1"
    fit = runs / f"a1-measured-prefix-{METHOD}-h100-v1"
    fits = fit, fit.with_name(f"{fit.name}-replay")
    registry = Registry.load()
    spec, groups, _, frame = load_frozen(registry, baseline, payload / "data/manifests/S07.json")
    plan = bind_fit(payload, baseline, fits, spec, frame)
    device, runtime = runtime_lock(METHOD, "cuda")
    runtime["packages"]["h5py"] = metadata.version("h5py")
    if runtime != read_document(fit / "runtime-lock.json"):
        raise ValueError("S07 A4 needs the same deterministic H100 runtime as A1")
    candidate = payload / "pilot-runs/S07/a4-origin-frame-b06-h100-v1"
    candidate.mkdir(parents=True, exist_ok=True)
    counts = run_m05_a4.history_counts(groups)
    with (candidate / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(candidate / "run-spec.json", plan, freeze=True)
        write_json(candidate / "runtime-lock.json", runtime, freeze=True)
        folds = {}
        for fold, split in plan["splits"].items():
            name = f"fold-{fold}.metrics.json"
            acquisition, = (name for name, role in split.items() if role == "test")
            for lane, fitted in zip(LANES, fits, strict=True):
                output = candidate / lane
                output.mkdir(exist_ok=True)
                metric = output / name
                if not metric.is_file():
                    print(f"S07 A4 {METHOD} {lane} fold {fold} on {runtime['cuda']['device_name']}", flush=True)
                    row = run_s06_a4.score_fold(fold, fitted, baseline, plan, lane, groups, frame, device, registry)
                    if (set(row["acquisition_scores"]) != {acquisition} or
                            row["scored_windows"] != counts[acquisition]["scored_windows"]):
                        raise ValueError(f"S07 A4 changed the accepted scoring population on fold {fold}")
                    write_json(metric, {**row, "acquisition": acquisition, **counts[acquisition]}, freeze=True)
            first, replay = (candidate / lane / name for lane in LANES)
            if first.read_bytes() != replay.read_bytes():
                raise ValueError(f"S07 independent A4 scores differ on fold {fold}")
            folds[fold] = read_document(first)
            print(f"S07 A4 {METHOD} fold {fold} replay verified", flush=True)
        register(baseline, candidate, fits, plan, runtime, folds)
        deltas = [row["scores"]["persistence"]["updated"] - row["scores"][METHOD]["updated"] for row in folds.values()]
        write_json(runs / "a4-b06-acceptance.json", {"source": "S07", "task": "A4", "variant": a4.VARIANT, "method": METHOD,
                   "status": "h100_observation_update_replays_verified", "run_spec_sha256": digest(candidate / "run-spec.json"),
                   "scored_windows": sum(row["scored_windows"] for row in folds.values()), "folds": folds,
                   "updated_persistence_minus_model": {"mean": mean(deltas), "sample_sd": stdev(deltas),
                                                       "wins": sum(x > 0 for x in deltas)}}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    run(parser.parse_args().payload.resolve())


if __name__ == "__main__":
    main()
