"""Verify completed M07 A1 runs and register their matched A4 follow-up scores."""

import argparse
import fcntl
from math import isfinite
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev, variance
from tempfile import TemporaryDirectory

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.m07_a4 import CONVERSION, FOLDS, LANES, VARIANT, VIEWS, a1_run, weight_name
from biowm.m07_a4_followup import METHODS as A4_METHODS, METRICS, TOLERANCE, freeze as freeze_a4, verify as verify_a4
from biowm import m07_b08_a4
from biowm.m07_benchmark import M07
from biowm.s02_benchmark import digest


A1_METHODS = ("B05", "B06", "B07", "B08")


def matching_file(primary, replay, name):
    if (primary / name).read_bytes() != (replay / name).read_bytes():
        raise ValueError(f"M07 independent replay differs in {primary.name}/{name}")
    return read_document(primary / name)


def a1_protocol(payload, method):
    primary, replay = (a1_run(payload, method, lane) for lane in LANES)
    baseline = a1_run(payload, "B01", "primary")
    plan = matching_file(primary, replay, "run-spec.json")
    runtime = matching_file(primary, replay, "runtime-lock.json")
    base_sha = digest(baseline / "run-spec.json")
    base = read_document(baseline / "run-spec.json")
    protocol = ("splits", "file_sha256", "measurements", "frame_minutes", "history_frames", "horizon_frames",
                "stride_frames", "visible_action_channels", "visible_context_keys")
    if ((plan["source"], plan["task"], plan["variant"], plan["methods"]) != ("M07", "A1", M07.variant, [method])
            or plan["baseline_protocol_sha256"] != base_sha or any(plan[key] != base[key] for key in protocol)
            or set(plan["splits"]) != set(FOLDS)
            or runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]):
        raise ValueError(f"M07 {method} A1 differs from the H100 acquisition-date protocol")
    return primary, replay, baseline, plan, runtime


def a1_fold(primary, replay, baseline, plan, method, fold):
    name = METRICS[fold]
    row = matching_file(primary, replay, name)
    matching_file(primary, replay, f"fold-{fold}.json")
    reference = read_document(baseline / name)
    acquisition, = (group for group, partition in plan["splits"][fold].items() if partition == "test")
    point = row["fold_nmae"][method]
    measured = row["acquisition_scores"][acquisition]
    comparator = reference["acquisition_scores"][acquisition]
    persistence = comparator["normalized_mae"]["persistence"]
    if (set(row["acquisition_scores"]) != set(reference["acquisition_scores"]) or row["fold"] != int(fold)
            or not isfinite(point) or not isfinite(persistence)
            or (measured["normalized_mae"][method], measured["normalized_mae"]["persistence"]) != (point, persistence)
            or any(row[key] != reference[key] for key in ("scored_cells", "scored_windows", "train_center", "train_scale"))
            or any(measured[key] != comparator[key] for key in ("scored_cells", "scored_windows", "windows_without_truth"))):
        raise ValueError(f"M07 {method} A1 changed the paired scoring cohort on fold {fold}")
    checkpoint = weight_name(method, fold)
    if not equal_checkpoint(primary / checkpoint, replay / checkpoint):
        raise ValueError(f"M07 {method} A1 checkpoint tensors differ on fold {fold}")
    return ({method: point, "persistence": persistence, "acquisition": acquisition,
             "scored_windows": row["scored_windows"], "checkpoint_sha256": digest(primary / checkpoint),
             "replay_checkpoint_sha256": digest(replay / checkpoint)}, row["fold_nmae"])


def a1_receipt(payload, method):
    primary, replay, baseline, plan, runtime = a1_protocol(payload, method)
    if not all((run / "summary.json").is_file() for run in (primary, replay)):
        raise ValueError(f"M07 {method} A1 needs both completed fits")
    summary = matching_file(primary, replay, "summary.json")
    if ((summary["source"], summary["task"], summary["variant"]) != ("M07", "A1", M07.variant)
            or set(summary["folds"]) != set(FOLDS)):
        raise ValueError(f"M07 {method} A1 summary does not cover the acquisition-date protocol")
    folds = {}
    for fold in FOLDS:
        folds[fold], scores = a1_fold(primary, replay, baseline, plan, method, fold)
        if scores != summary["folds"][fold]:
            raise ValueError(f"M07 {method} A1 summary differs from the scores on fold {fold}")

    def describe(values):
        return {"mean": mean(values), "sample_sd": stdev(values), "sample_variance": variance(values)}

    gains = [row["persistence"] - row[method] for row in folds.values()]
    macro = {label: describe([row[label] for row in folds.values()]) for label in (method, "persistence")}
    return {"source": "M07", "task": "A1", "method": method, "status": "h100_independent_replay_verified",
            "primary": primary.name, "replay": replay.name, "source_file_sha256": plan["file_sha256"],
            "baseline_protocol_sha256": plan["baseline_protocol_sha256"], "protocol_sha256": digest(primary / "run-spec.json"),
            "runtime_lock_sha256": digest(primary / "runtime-lock.json"), "runtime": runtime["cuda"]["device_name"],
            "replay_matched_folds": list(folds), "folds": folds, "fold_statistics": macro,
            "paired_improvement": describe(gains), f"{method}_folds_below_persistence": sum(x > 0 for x in gains)}


def publish_a4(payload, batch, method, a1):
    root = batch / method
    accepted = payload / "runs/M07"
    receipt = root / "verification.json"
    if not receipt.is_file():
        raise ValueError(f"M07 {method} A4 needs all seven independently scored replay folds")
    plan_path = root / "run-spec.json"
    plan = read_document(plan_path)
    runtime = read_document(root / "runtime-lock.json")
    proof = read_document(receipt)
    if ((plan["source"], plan["task"], plan["variant"], plan["conversion"], plan["methods"])
            != ("M07", "A4", VARIANT, CONVERSION, [method])
            or (proof["method"], proof["status"], proof["run_spec_sha256"]) != (
                method, "h100_observation_update_replays_verified", digest(plan_path))
            or plan["original_a4_receipt_sha256"] != digest(accepted / "a4-acceptance.json")
            or plan["a1_protocol_sha256"] != a1["protocol_sha256"]
            or digest(root / "runtime-lock.json") != a1["runtime_lock_sha256"]
            or not verify_a4(payload, root, plan, method, runtime)):
        raise ValueError(f"M07 {method} A4 differs from its frozen replay evidence")
    run_name = f"a4-origin-frame-{method}-h100-v1"
    for lane, suffix in zip(LANES, ("", "-replay"), strict=True):
        with TemporaryDirectory(prefix=".m07-a4-followup-", dir=accepted) as temp:
            stage = Path(temp) / run_name
            stage.mkdir()
            for name in ("run-spec.json", "runtime-lock.json"):
                copyfile(root / name, stage / name)
            folds = {}
            fit = a1_run(payload, method, lane)
            hash_field = "checkpoint_sha256" if lane == "primary" else "replay_checkpoint_sha256"
            for fold, filename in METRICS.items():
                pointer = f"fold-{fold}.json"
                copyfile(root / pointer, stage / pointer)
                copyfile(root / lane / filename, stage / filename)
                weights = fit / weight_name(method, fold)
                if digest(weights) != a1["folds"][fold][hash_field]:
                    raise ValueError(f"M07 {method} changed its {lane} weights on fold {fold}")
                copyfile(weights, stage / weights.name)
                folds[fold] = {method: proof["folds"][fold]["scores"][method]["update_gain"]}
            write_json(stage / "summary.json", {"source": "M07", "task": "A4", "variant": VARIANT,
                       "methods": [method], "folds": folds})
            target = accepted / (run_name + suffix)
            if not target.exists():
                stage.rename(target)
            elif ({p.name for p in stage.iterdir()} != {p.name for p in target.iterdir()}
                  or any(digest(p) != digest(target / p.name) for p in stage.iterdir())):
                raise ValueError(f"Saved M07 A4 evidence differs at {target}")
    write_json(accepted / f"a4-{method.lower()}-verification.json", proof, freeze=True)
    print(f"Registered M07 {method} A4 on seven verified H100 folds", flush=True)


def b08_a4_fold(path, a1_metrics, a1_fold, plan, runtime, reference, lane, fold, training_windows):
    row = read_document(path)
    method = m07_b08_a4.METHOD
    checkpoint = "checkpoint_sha256" if lane == "primary" else "replay_checkpoint_sha256"
    expected_tag = ("M07", "A4", VARIANT, method, lane, int(fold), "h100_matched_noise_fold_scored")
    actual_tag = tuple(row.get(key) for key in ("source", "task", "variant", "method", "lane", "fold", "status"))
    anchors = {"a1_checkpoint_sha256": a1_fold[checkpoint], "a1_metrics_sha256": digest(a1_metrics),
               "a1_protocol_sha256": plan["a1_protocol_sha256"], "a4_reference_sha256": plan["original_a4_receipt_sha256"],
               "scorer_sha256": plan["source_code_sha256"][Path(m07_b08_a4.__file__).name],
               "runtime": runtime, "training_windows": training_windows, "rng_seed": m07_b08_a4.SEED + int(fold),
               "rng_rule": plan["rng_rule"], "acquisition": a1_fold["acquisition"], "windows_without_truth": 0,
               "scored_windows": a1_fold["scored_windows"], "scored_cells": reference["scored_cells"]}
    if actual_tag != expected_tag or any(row.get(key) != value for key, value in anchors.items()):
        raise ValueError(f"M07 B08 A4 candidate differs from the frozen fit in {lane} fold {fold}")
    scores = row["normalized_mae"]
    if set(scores) != set(m07_b08_a4.SCORES) or any(not isfinite(value) or value < 0 for value in scores.values()):
        raise ValueError(f"Invalid M07 B08 A4 scores in {lane} fold {fold}")
    expected_scores = {f"{method}.updated": a1_fold[method],
                       **{f"persistence.{view}": reference["scores"]["persistence"][view] for view in VIEWS}}
    distances = {key: abs(scores[key] - value) for key, value in expected_scores.items()}
    if row.get("reference_absolute_differences") != distances or any(value > TOLERANCE for value in distances.values()):
        raise ValueError(f"M07 B08 A4 scores differ from the matched reference in {lane} fold {fold}")
    paired = {key: {view: scores[f"{key}.{view}"] for view in VIEWS} for key in (method, "persistence")}
    for values in paired.values():
        values["update_gain"] = values["frozen"] - values["updated"]
    return {**{key: row[key] for key in ("fold", "acquisition", "scored_cells", "scored_windows", "windows_without_truth")},
            "scores": paired}


def b08_fold_receipt(payload, fold):
    method = m07_b08_a4.METHOD
    primary, replay, baseline, a1_plan, runtime = a1_protocol(payload, method)
    verified, _ = a1_fold(primary, replay, baseline, a1_plan, method, fold)
    accepted = payload / "runs/M07"
    proof_path = accepted / "a4-acceptance.json"
    proof = read_document(proof_path)
    if ((proof["source"], proof["task"], proof["variant"], proof["status"]) !=
            ("M07", "A4", VARIANT, "h100_observation_update_replays_verified") or
            proof["baseline_protocol_sha256"] != a1_plan["baseline_protocol_sha256"] or
            proof["run_spec_sha256"] != digest(accepted / "a4-origin-frame-h100-v1/run-spec.json")):
        raise ValueError("M07 B08 requires its accepted A4 comparison protocol")
    scorer = Path(m07_b08_a4.__file__)
    plan = {"a1_protocol_sha256": digest(primary / "run-spec.json"), "original_a4_receipt_sha256": digest(proof_path),
            "source_code_sha256": {scorer.name: digest(scorer)},
            "rng_rule": "Recreate post-fit CUDA and NumPy state and use common draws across origin views."}
    training_windows = sum(group["prediction_windows"] for group in a1_plan["measurements"]
                           if a1_plan["splits"][fold][group["id"]] == "train")
    candidates = payload / "pilot-runs/M07/a4-b08-matched-noise-v1"
    scores, candidate_digests = {}, {}
    for lane, run in zip(LANES, (primary, replay), strict=True):
        path = candidates / lane / f"fold-{fold}.json"
        candidate_digests[lane] = digest(path)
        scores[lane] = b08_a4_fold(path, run / METRICS[fold], verified, plan, runtime,
                                   proof["folds"][fold], lane, fold, training_windows)
        if digest(path) != candidate_digests[lane]:
            raise ValueError(f"M07 B08 changed its {lane} A4 score during verification")
    if scores["primary"] != scores["replay"]:
        raise ValueError(f"M07 B08 matched A4 scores differ on replay fold {fold}")
    return {"source": "M07", "task": "A4", "variant": VARIANT, "method": method,
            "status": "h100_independent_fold_replay_verified", "runtime": runtime["cuda"]["device_name"],
            "runtime_lock_sha256": digest(primary / "runtime-lock.json"), "a1_metrics_sha256": digest(primary / METRICS[fold]),
            "a1_protocol_sha256": plan["a1_protocol_sha256"], "a4_reference_sha256": plan["original_a4_receipt_sha256"],
            "a4_candidate_receipt_sha256": candidate_digests, "training_windows": training_windows,
            "a1_scores_and_checkpoints": verified, **scores["primary"]}


def publish_b08_a4(payload, a1):
    method = m07_b08_a4.METHOD
    candidates = payload / "pilot-runs/M07/a4-b08-matched-noise-v1"
    receipts = {lane: {fold: candidates / lane / f"fold-{fold}.json" for fold in FOLDS} for lane in LANES}
    if not all(path.is_file() for lane in receipts.values() for path in lane.values()):
        raise ValueError("M07 B08 A4 needs all seven primary and seven independent replay scores")
    accepted = payload / "runs/M07"
    reference = accepted / "a4-origin-frame-h100-v1/run-spec.json"
    proof = read_document(accepted / "a4-acceptance.json")
    _, groups, _ = M07().load(payload / "data/manifests/M07.json")
    runtime = read_document(a1_run(payload, method, "primary") / "runtime-lock.json")
    scorer = Path(m07_b08_a4.__file__)
    with TemporaryDirectory(prefix=".m07-b08-a4-", dir=candidates) as temporary:
        batch = Path(temporary)
        root = batch / method
        root.mkdir()
        plan = freeze_a4(payload, root, reference, proof, method, groups)
        plan["source_code_sha256"][scorer.name] = digest(scorer)
        plan["rng_rule"] = "Recreate post-fit CUDA and NumPy state and use common draws across origin views."
        plan["candidate_receipt_sha256"] = {lane: {fold: digest(path) for fold, path in paths.items()}
                                            for lane, paths in receipts.items()}
        write_json(root / "run-spec.json", plan)
        write_json(root / "runtime-lock.json", runtime)
        windows = {fold: sum(group.spec()["prediction_windows"] for group in groups
                             if plan["splits"][fold][group.id] == "train") for fold in FOLDS}
        for lane in LANES:
            (root / lane).mkdir()
            fit = a1_run(payload, method, lane)
            for fold, name in METRICS.items():
                path = receipts[lane][fold]
                row = b08_a4_fold(path, fit / name, a1["folds"][fold], plan, runtime,
                                  proof["folds"][fold], lane, fold, windows[fold])
                if digest(path) != plan["candidate_receipt_sha256"][lane][fold]:
                    raise ValueError(f"M07 B08 A4 candidate changed during verification in {lane} fold {fold}")
                write_json(root / lane / name, row)
        if not verify_a4(payload, root, plan, method, runtime):
            raise ValueError("M07 B08 A4 needs all seven independent replay folds")
        publish_a4(payload, batch, method, a1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--method", choices=A1_METHODS, required=True)
    parser.add_argument("--a4", action="store_true", help="Also register the independently replayed A4 scores")
    parser.add_argument("--fold", choices=FOLDS, help="Verify one B08 A1 and A4 fold as soon as its independent replay scores exist")
    args = parser.parse_args()
    if args.fold and (args.method != m07_b08_a4.METHOD or not args.a4):
        parser.error("Single-fold verification requires --method B08 --a4")
    if args.a4 and args.method not in (*A4_METHODS, m07_b08_a4.METHOD):
        parser.error("A4 follow-up is defined for B05, B06 and B08")
    payload = args.payload.resolve()
    runs = payload / "runs/M07"
    lock_name = f".publish-{args.method.lower()}-followup"
    if args.fold:
        lock_name += f"-fold-{args.fold}"
    with (runs / f"{lock_name}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.fold:
            receipt = b08_fold_receipt(payload, args.fold)
            root = payload / "pilot-runs/M07/a4-b08-matched-noise-v1/verified-replay"
            root.mkdir(exist_ok=True)
            write_json(root / f"fold-{args.fold}.json", receipt, freeze=True)
            print(f"Verified M07 B08 A1 and A4 independent H100 replay fold {args.fold}", flush=True)
            return
        a1 = a1_receipt(payload, args.method)
        write_json(runs / f"a1-{args.method.lower()}-verification.json", a1, freeze=True)
        print(f"Verified M07 {args.method} A1 on seven H100 acquisition folds", flush=True)
        if args.a4:
            if args.method == m07_b08_a4.METHOD:
                publish_b08_a4(payload, a1)
            else:
                publish_a4(payload, payload / "pilot-runs/M07/a4-followup-h100-v1", args.method, a1)


if __name__ == "__main__":
    main()
