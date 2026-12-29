"""Register matched S06 B06 and persistence after four identical H100 replays."""

import argparse
from dataclasses import replace
import fcntl
from math import isclose
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev, variance
from tempfile import TemporaryDirectory

from biowm import s06_a4_adapter as a4
from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.prefix_models import load_frozen
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import paired
from biowm.s04_a4 import COUNTS, require_match
from scripts.run_s06_a4 import FOLDS, LANES, METHOD, SOURCE, VARIANT, freeze


def checked_candidate(candidate, baseline, primary, fit_plan, groups):
    proof = read_document(candidate / "verification.json")
    runtime = read_document(candidate / "runtime-lock.json")
    if ((proof["source"], proof["task"], proof["method"], proof["variant"], proof["status"])
            != (SOURCE, "A4", METHOD, VARIANT, "h100_candidate_replays_verified")
            or proof["run_spec_sha256"] != digest(candidate / "run-spec.json")
            or read_document(candidate / "run-spec.json") != fit_plan or set(proof["folds"]) != set(FOLDS)
            or runtime != read_document(primary / "runtime-lock.json")
            or runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]):
        raise ValueError("S06 A4 requires all four verified independent H100 scoring folds")
    windows = {group.id: group.spec()["prediction_windows"] for group in groups}
    for fold, row in proof["folds"].items():
        name = f"fold-{fold}.metrics.json"
        first, replay = (candidate / lane / name for lane in LANES)
        metrics = read_document(primary / f"{METHOD}.{name}")["acquisition_scores"]
        reference = read_document(baseline / name)["acquisition_scores"]
        visible = row["acquisition_scores"]
        assigned = {key for key, role in fit_plan["splits"][fold].items() if role == "test"}
        if (first.read_bytes() != replay.read_bytes() or read_document(first) != row
                or row["fold"] != int(fold) or set(visible) != assigned or set(metrics) != assigned
                or set(reference) != assigned or row["scored_windows"] != sum(windows[key] for key in assigned)):
            raise ValueError(f"S06 fold {fold} scores do not match the independently replayed acquisition membership")
        for name, group in visible.items():
            if (group["scored_windows"] != windows[name] or any(group[key] != expected[key]
                    for key in COUNTS for expected in (metrics[name], reference[name]))):
                raise ValueError(f"S06 fold {fold} changed the scoring population for {name}")
            require_match({"normalized_mae": group["scores"][METHOD]["updated"]},
                          metrics[name]["methods"][METHOD], f"S06 {name} A4 registration")
            eps = fit_plan["reference_a1_comparison_epsilon"]
            if not isclose(group["scores"]["persistence"]["updated"], reference[name]["methods"]["persistence"]["normalized_mae"],
                           rel_tol=eps, abs_tol=eps):
                raise ValueError(f"S06 fold {fold} changed the revealed persistence reference for {name}")
        for label in (METHOD, "persistence"):
            points = [group["scores"][label] for group in visible.values()]
            aggregate = paired(*(mean(point[view] for point in points) for view in ("frozen", "updated")))
            if aggregate != row["scores"][label] or aggregate["update_gain"] != row["fold_update_gain"][label]:
                raise ValueError(f"S06 fold {fold} summary differs from the acquisition-weighted scores for {label}")
    return proof, runtime


def write_run(directory, candidate, baseline, fitted, plan, proof, runtime, lane, method):
    directory.mkdir()
    write_json(directory / "run-spec.json", {**plan, "methods": [method], "conversion": a4.CONVERSION,
              "adapter_sha256": digest(Path(a4.__file__))})
    write_json(directory / "runtime-lock.json", runtime)
    dataset = a4.adapter()
    for fold in FOLDS:
        descriptor = directory / f"fold-{fold}.json"
        write_json(descriptor, {"source": SOURCE, "task": "A4", "variant": VARIANT, "fold": int(fold),
                    "a1_fold": str(baseline / descriptor.name)})
        if lane == "primary" and method == METHOD:
            hidden, revealed, target = next(dataset.paired_examples(descriptor, "test"))
            last = tuple(row for row in revealed.observations if row.available_at == revealed.origin)
            if (len(last) != len(dataset.features) or replace(revealed, observations=hidden.observations) != hidden
                    or hidden.observations != tuple(row for row in revealed.observations if row.available_at < revealed.origin)
                    or target.example_id != revealed.example_id or target.targets_at != revealed.targets_at
                    or target.independent_unit_id not in proof["folds"][fold]["acquisition_scores"]):
                raise ValueError(f"S06 fold {fold} does not expose paired views at the same forecast origin")
        metric = f"fold-{fold}.metrics.json"
        copyfile(candidate / lane / metric, directory / metric)
        if method == METHOD:
            weight = f"{METHOD}.fold-{fold}.pt"
            copyfile(fitted / weight, directory / weight)
            if digest(directory / weight) != plan["checkpoint_sha256"][fold][lane]:
                raise ValueError(f"S06 copied checkpoint differs in fold {fold}")
    write_json(directory / "summary.json", {"source": SOURCE, "task": "A4", "variant": VARIANT, "methods": [method],
               "folds": {fold: {method: row["fold_update_gain"][method]} for fold, row in proof["folds"].items()}})


def publish(payload, candidate):
    root = payload / "runs" / SOURCE
    baseline = root / "a1-figure3-v1"
    primary = root / f"a1-figure3-{METHOD}-h100-v1"
    runs = primary, primary.with_name(f"{primary.name}-replay")
    spec, groups, _, _ = load_frozen(Registry.load(), baseline, payload / "data/manifests/S06.json")
    plan = freeze(payload, baseline, runs, spec)
    proof, runtime = checked_candidate(candidate, baseline, primary, plan, groups)
    rows = {acq: record for fold in proof["folds"].values() for acq, record in fold["acquisition_scores"].items()}
    if len(rows) != len(groups) or sum(row["scored_windows"] for row in rows.values()) != sum(
            fold["scored_windows"] for fold in proof["folds"].values()):
        raise ValueError("S06 separate held-out acquisition cohorts must partition the evaluation")
    leads = [row["scores"]["persistence"]["updated"] - row["scores"][METHOD]["updated"] for row in rows.values()]
    with TemporaryDirectory(prefix=".s06-a4-", dir=root) as temp:
        for lane, fitted in zip(LANES, runs, strict=True):
            for method in (METHOD, "persistence"):
                name = f"a4-origin-frame-{method}-h100-v1" + ("-replay" if lane == "replay" else "")
                write_run(Path(temp) / name, candidate, baseline, fitted, plan, proof, runtime, lane, method)
        staged = tuple(Path(temp).iterdir())
        for directory in staged:
            target = root / directory.name
            if target.exists() and ({p.name for p in target.iterdir()} != {p.name for p in directory.iterdir()}
                                    or any(digest(p) != digest(target / p.name) for p in directory.iterdir())):
                raise ValueError(f"S06 saved A4 evidence differs at {target}")
        for directory in staged:
            if not (root / directory.name).exists():
                directory.rename(root / directory.name)
    write_json(root / "a4-b06-acceptance.json", {**proof, "status": "h100_observation_update_replays_verified",
               "scored_windows": sum(row["scored_windows"] for row in rows.values()),
               "acquisition_statistics": {"count": len(rows), "revealed_model_wins": sum(value > 0 for value in leads),
                                          "revealed_model_persistence_gain_mean": mean(leads),
                                          "revealed_model_persistence_gain_sample_sd": stdev(leads),
                                          "revealed_model_persistence_gain_sample_variance": variance(leads)}}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    candidate = payload / "pilot-runs/S06/a4-origin-frame-b06-h100-v1"
    with (candidate / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(payload, candidate)


if __name__ == "__main__":
    main()
