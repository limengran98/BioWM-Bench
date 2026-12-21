"""Register the matched S04 A4 runs once all independent H100 scores agree."""

import argparse
import fcntl
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np

from biowm import s04_a4 as a4
from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.prefix_forecast import HISTORY
from biowm.s02_benchmark import digest
from scripts.summarize_a4_paired_reveal import validate_scores


def verified_method(runs, baseline, candidate, method):
    root = candidate / method
    plan = read_document(root / "run-spec.json")
    proof = read_document(root / "replay-check.json")
    first, replay = a4.a1_runs(runs, method)
    if ((plan["source"], plan["task"], plan["variant"], plan["methods"]) != ("S04", "A4", a4.VARIANT, [method])
            or plan["baseline_protocol_sha256"] != digest(baseline / "run-spec.json")
            or plan["a1_fit_spec_sha256"] != digest(first / "run-spec.json")
            or plan["checkpoint_sha256"] != a4.verify_a1(first, replay, method, f"{method}.")
            or proof["audited_replay_folds"] != list(a4.FOLDS) or proof["status"] != "candidate_replay_verified"
            or proof["run_spec_sha256"] != digest(root / "run-spec.json")):
        raise ValueError(f"S04 {method} A4 run plan or independent fit differs")
    for name, expected in plan["scoring_code_sha256"].items():
        if digest(Path(a4.__file__).with_name(name)) != expected:
            raise ValueError(f"S04 {method} scoring code differs in {name}")
    lock = read_document(root / "primary/runtime-lock.json")
    if (lock != read_document(root / "replay/runtime-lock.json") or lock != read_document(first / "runtime-lock.json")
            or lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"]):
        raise ValueError(f"S04 {method} scores require paired H100 runtime locks")
    splits = read_document(baseline / "run-spec.json")["splits"]
    if splits != plan["splits"]:
        raise ValueError(f"S04 {method} must use the frozen held-out dates")
    folds = {}
    for fold in a4.FOLDS:
        name = f"fold-{fold}.metrics.json"
        score_path = root / "primary" / name
        if score_path.read_bytes() != (root / "replay" / name).read_bytes():
            raise ValueError(f"S04 {method} A4 primary and replay differ on fold {fold}")
        row = read_document(score_path)
        day, = (name for name, phase in splits[fold].items() if phase == "test")
        if (row["fold"], row["acquisition"]) != (int(fold), day) or set(row["scores"]) != {method, "persistence"}:
            raise ValueError(f"S04 {method} A4 has a wrong held-out fold identity")
        for label, path in ((method, first / f"{method}.{name}"), ("persistence", baseline / name)):
            expected = read_document(path)["acquisition_scores"][day]
            values = row["scores"][label]
            validate_scores(values)
            a4.require_match({"normalized_mae": values["updated"]}, expected["methods"][label], f"{label} fold {fold}")
            if any(row[key] != expected[key] for key in a4.COUNTS) or row["fold_update_gain"][label] != values["update_gain"]:
                raise ValueError(f"S04 {method} A4 cohort or gain differs on fold {fold}")
        folds[fold] = row
    return root, plan, (first, replay), folds


def persistence_folds(rows):
    return {fold: {"fold": row["fold"], "acquisition": row["acquisition"], **{key: row[key] for key in a4.COUNTS},
                   "scores": row["scores"]["persistence"], "fold_update_gain": {"persistence": row["scores"]["persistence"]["update_gain"]}}
            for fold, row in rows.items()}


def summarize(rows, method):
    scores = [row["scores"][method] for row in rows.values()]
    gains = [row["update_gain"] for row in scores]
    result = {key: mean(row[key] for row in scores) for key in ("frozen", "updated", "update_gain")}
    result.update(fold_sample_sd=stdev(gains), folds_improved=sum(value > 0 for value in gains),
                  wins_vs_persistence={view: sum(row["scores"][method][view] < row["scores"]["persistence"][view]
                                                for row in rows.values()) for view in ("frozen", "updated")})
    return result


def write_run(output, method, plan, baseline, rows, lock, fitted=None):
    output.mkdir()
    for label, row in rows.items():
        name = f"fold-{label}"
        write_json(output / f"{name}.json", {"task": "A4", "fold": int(label), "a1_fold": str(baseline / f"{name}.json")})
        write_json(output / f"{name}.metrics.json", row)
        if fitted is not None:
            checkpoint = f"{method}.{name}.pt"
            copyfile(fitted / checkpoint, output / checkpoint)
    write_json(output / "run-spec.json", plan)
    write_json(output / "runtime-lock.json", lock)
    write_json(output / "summary.json", {"source": "S04", "task": "A4", "variant": a4.VARIANT,
               "methods": [method], "folds": {fold: {method: row["fold_update_gain"][method]} for fold, row in rows.items()}})


def audit_visibility(payload, staged):
    dataset = a4.adapter()
    _, groups, _ = dataset.load(payload / "data/manifests/S04.json")
    by_acquisition = {}
    for group in groups:
        earlier = eligible = 0
        for start in group.starts:
            origin = group.eligible(start)
            prior = np.isfinite(group.values[:, start:start + HISTORY - 1, 0])
            if (origin & ~prior.any(axis=1)).any():
                raise ValueError(f"S04 {group.id} has an eligible window without a visible persistence input")
            eligible += int(origin.sum())
            earlier += int((origin & ~prior[:, -1]).sum())
        by_acquisition[group.id] = {"eligible_windows": eligible, "persistence_uses_earlier_frame": earlier}
    run = staged / f"a4-origin-frame-{a4.METHODS[0]}-h100-v1"
    for fold in a4.FOLDS:
        pointer = run / f"fold-{fold}.json"
        for partition in ("train", "test"):
            hidden, full, target = next(dataset.paired_examples(pointer, partition))
            if (hidden.example_id != full.example_id or hidden.origin != full.origin or hidden.actions != full.actions
                    or hidden.targets_at != full.targets_at or full.targets_at != target.targets_at
                    or hidden.observations != full.observations[:-1] or full.observations[-1].available_at != full.origin):
                raise ValueError(f"S04 A4 interface changes more than one revealed frame in fold {fold}")
    return by_acquisition


def register_runs(staged, runs):
    for directory in staged.iterdir():
        target = runs / directory.name
        if target.exists() and ({p.name for p in target.iterdir()} != {p.name for p in directory.iterdir()}
                                or any(digest(p) != digest(target / p.name) for p in directory.iterdir())):
            raise ValueError(f"S04 saved A4 evidence differs in {target}")
    for directory in staged.iterdir():
        target = runs / directory.name
        if not target.exists():
            directory.rename(target)


def publish_b07(payload):
    runs = payload / "runs/S04"
    baseline = runs / "a1-optofgfr-v1"
    candidate = payload / "pilot-runs/S04/a4-origin-frame-h100-v1"
    method = "B07"
    with (candidate / ".publish-b07.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        root, plan, fits, rows = verified_method(runs, baseline, candidate, method)
        reference = runs / "a4-acceptance.json"
        accepted = read_document(reference)
        if (accepted["status"] != "h100_observation_update_replays_verified"
                or accepted["baseline_protocol_sha256"] != plan["baseline_protocol_sha256"]
                or persistence_folds(rows) != accepted["references"]):
            raise ValueError("S04 B07 A4 changed the verified persistence reference")
        with TemporaryDirectory(prefix=".s04-a4-b07-", dir=runs) as scratch:
            staged = Path(scratch)
            for lane, fit in zip(a4.LANES, fits, strict=True):
                suffix = "" if lane == "primary" else "-replay"
                runtime = read_document(root / lane / "runtime-lock.json")
                write_run(staged / f"a4-origin-frame-B07-h100-v1{suffix}", method, plan, baseline, rows, runtime, fit)
            register_runs(staged, runs)
        write_json(runs / "a4-b07-verification.json", {"source": "S04", "task": "A4", "method": method,
                   "variant": a4.VARIANT, "status": "h100_observation_update_replays_verified",
                   "run_spec_sha256": digest(root / "run-spec.json"), "reference_receipt_sha256": digest(reference),
                   "folds": rows, "fold_macro": summarize(rows, method)}, freeze=True)
        print("Registered S04 B07 A4 on three verified H100 folds", flush=True)


def publish(payload):
    runs = payload / "runs/S04"
    baseline = runs / "a1-optofgfr-v1"
    batch = payload / "pilot-runs/S04/a4-origin-frame-h100-v1"
    checked = {method: verified_method(runs, baseline, batch, method) for method in a4.METHODS}
    first = a4.METHODS[0]
    reference = persistence_folds(checked[first][3])
    if any(persistence_folds(rows) != reference for _, _, _, rows in checked.values()):
        raise ValueError("S04 A4 methods scored different persistence cohorts or values")
    with TemporaryDirectory(prefix=".s04-a4-", dir=runs) as scratch:
        staged = Path(scratch)
        for method, (root, plan, fit, rows) in checked.items():
            for lane, weight_folder in zip(a4.LANES, fit, strict=True):
                suffix = "" if lane == "primary" else "-replay"
                lock = read_document(root / lane / "runtime-lock.json")
                write_run(staged / f"a4-origin-frame-{method}-h100-v1{suffix}", method, plan, baseline, rows, lock, weight_folder)
                if method == first:
                    reference_plan = {key: value for key, value in plan.items() if key not in ("checkpoint_sha256", "a1_fit_spec_sha256")}
                    write_run(staged / f"a4-origin-frame-persistence-h100-v1{suffix}", "persistence",
                              {**reference_plan, "methods": ["persistence"]}, baseline, reference, lock)
        visibility = audit_visibility(payload, staged)
        if any(visibility[row["acquisition"]]["eligible_windows"] != row["scored_windows"] + row["windows_without_truth"]
               for row in reference.values()):
            raise ValueError("S04 verified scores and visible input eligibility differ")
        register_runs(staged, runs)
    write_json(runs / "a4-acceptance.json", {"source": "S04", "task": "A4", "variant": a4.VARIANT,
               "status": "h100_observation_update_replays_verified", "baseline_protocol_sha256": digest(baseline / "run-spec.json"),
               "visibility_audit": visibility, "references": reference, "methods": {method: {"fold_macro": summarize(rows, method), "folds": rows,
                   "candidate_plan_sha256": digest(root / "run-spec.json")} for method, (root, _, _, rows) in checked.items()}}, freeze=True)
    print("Registered S04 A4 on three verified H100 scoring folds for five methods and matched persistence", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    root = payload / "pilot-runs/S04/a4-origin-frame-h100-v1"
    with (root / ".publish.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(payload)


if __name__ == "__main__":
    main()
