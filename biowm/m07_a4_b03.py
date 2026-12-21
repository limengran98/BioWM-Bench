"""Evaluate the accepted M07 B03 checkpoints on the existing A4 reveal protocol."""

import argparse
import fcntl
from math import isclose, isfinite
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .m07_a4 import (CONVERSION, FOLDS, LANES, VARIANT, VIEWS, a1_run, adapter,
                     check_interface, frozen_persistence, frozen_predictor, weight_name)
from .m07_benchmark import M07
from .prefix_forecast import normalization
from .prefix_models import runtime_lock
from .registry import Registry
from .s02_benchmark import digest
from .s09_h100 import score


METHOD = "B03"
REFERENCE = "a4-origin-frame-h100-v1"
FOLDER = "a4-origin-frame-B03-h100-v1"
COMPARISON_TOLERANCE = 1e-12
FOLD_METRICS = tuple(f"fold-{fold}.metrics.json" for fold in FOLDS)
RUN_FILES = ("runtime-lock.json", "summary.json", *FOLD_METRICS)


def freeze(payload, root):
    runs = payload / "runs/M07"
    a4_path = runs / REFERENCE / "run-spec.json"
    a4 = read_document(a4_path)
    a4_receipt = runs / "a4-acceptance.json"
    a4_proof = read_document(a4_receipt)
    first, replay = (a1_run(payload, METHOD, lane) for lane in LANES)
    a1_receipt = runs / "a1-b03-verification.json"
    a1_proof = read_document(a1_receipt)
    a1 = read_document(first / "run-spec.json")
    if ((a4["source"], a4["task"], a4["variant"], a4["conversion"]) != ("M07", "A4", VARIANT, CONVERSION)
            or a4_proof["run_spec_sha256"] != digest(a4_path)
            or a4_proof["status"] != "h100_observation_update_replays_verified"
            or a1_proof["status"] != "h100_independent_replay_verified"
            or a1_proof["protocol_sha256"] != digest(first / "run-spec.json")
            or set(a1_proof["replay_matched_folds"]) != set(a4["splits"]) or set(a4["splits"]) != set(FOLDS)
            or a1["splits"] != a4["splits"] or a1["baseline_protocol_sha256"] != a4["baseline_protocol_sha256"]):
        raise ValueError("M07 B03 A4 requires the accepted A1 checkpoints and original A4 protocol")
    for filename in ("run-spec.json", *RUN_FILES):
        if (first / filename).read_bytes() != (replay / filename).read_bytes():
            raise ValueError(f"M07 B03 A1 replay differs in {filename}")
    hashes = {lane: {} for lane in LANES}
    for fold in FOLDS:
        name = weight_name(METHOD, fold)
        if not equal_checkpoint(first / name, replay / name):
            raise ValueError(f"M07 B03 A1 weights differ on fold {fold}")
        for lane, path, field in zip(LANES, (first, replay), ("checkpoint_sha256", "replay_checkpoint_sha256"), strict=True):
            hashes[lane][fold] = digest(path / name)
            if hashes[lane][fold] != a1_proof["folds"][fold][field]:
                raise ValueError(f"M07 B03 A1 checkpoint differs from its receipt on {lane} fold {fold}")
    sources = ("m07_a4_b03.py", "m07_a4.py", "m07_benchmark.py", "grouped_prefix.py", "s09_h100.py",
               "prefix_forecast.py", "trajectory_models.py")
    plan = {"source": "M07", "task": "A4", "variant": VARIANT, "version": M07.version,
            "conversion": CONVERSION, "track": "controlled", "methods": [METHOD], "splits": a4["splits"],
            "history_frames": a4["history_frames"], "horizon_frames": a4["horizon_frames"],
            "reveal_minutes": a4["reveal_minutes"], "baseline_protocol_sha256": a4["baseline_protocol_sha256"],
            "original_a4_protocol_sha256": digest(a4_path), "original_a4_receipt_sha256": digest(a4_receipt),
            "a1_verification_sha256": digest(a1_receipt), "checkpoint_sha256": hashes,
            "source_code_sha256": {name: digest(Path(__file__).with_name(name)) for name in sources}}
    write_json(root / "run-spec.json", plan, freeze=True)
    return plan, a4_proof


def evaluate(payload, original, groups, assignments, fold, lane, registry, device):
    train = [group for group in groups if assignments[group.id] == "train"]
    heldout, = (group for group in groups if assignments[group.id] == "test")
    center, scale = normalization(train)
    fitted = a1_run(payload, METHOD, lane)
    weights = torch.load(fitted / weight_name(METHOD, fold), map_location="cpu", weights_only=True)
    if (weights["method"], weights["fold"], weights["feature_center"], weights["feature_scale"]) != (
            METHOD, int(fold), center.tolist(), scale.tolist()):
        raise ValueError(f"M07 B03 A4 checkpoint normalization differs on fold {fold}")
    model = registry.initialize_trajectory(METHOD, observations=1, actions=0, outputs=1).to(device).eval()
    model.load_state_dict(weights["state_dict"])
    labels = tuple(f"{label}.{view}" for label in (METHOD, "persistence") for view in VIEWS)
    result = score(heldout, (frozen_predictor(model), model, frozen_persistence), center, scale,
                   M07.frame_minutes, device, methods=labels)
    scores = result.pop("normalized_mae")
    previous = read_document(fitted / f"fold-{fold}.metrics.json")
    checks = {f"{METHOD}.updated": previous["fold_nmae"][METHOD],
              **{f"persistence.{view}": original["scores"]["persistence"][view] for view in VIEWS}}
    if (heldout.id != original["acquisition"] or result["windows_without_truth"] != 0
            or any(result[key] != original[key] or result[key] != previous[key]
                   for key in ("scored_cells", "scored_windows"))
            or any(not isfinite(value) for value in scores.values())
            or any(not isclose(scores[key], value, rel_tol=0, abs_tol=COMPARISON_TOLERANCE)
                   for key, value in checks.items())):
        raise ValueError(f"M07 B03 A4 cohort, retained A1 or matched reference differs on fold {fold}")
    paired = {label: {view: scores[f"{label}.{view}"] for view in VIEWS} for label in (METHOD, "persistence")}
    for row in paired.values():
        row["update_gain"] = row["frozen"] - row["updated"]
    return {**result, "fold": int(fold), "acquisition": heldout.id, "scores": paired,
            "fold_update_gain": {METHOD: paired[METHOD]["update_gain"]}}


def run(payload, root, plan, proof, lane):
    dataset = M07()
    _, groups, _ = dataset.load(payload / "data/manifests/M07.json")
    if dataset.assignments(groups) != plan["splits"]:
        raise ValueError("M07 B03 A4 data do not match the accepted acquisition split")
    device, lock = runtime_lock(METHOD, "cuda")
    if lock != read_document(a1_run(payload, METHOD, lane) / "runtime-lock.json"):
        raise ValueError("M07 B03 A4 requires the accepted H100 runtime")
    directory = root / lane
    directory.mkdir(exist_ok=True)
    write_json(directory / "runtime-lock.json", lock, freeze=True)
    registry, gains = Registry.load(), {}
    for fold in FOLDS:
        file = directory / f"fold-{fold}.metrics.json"
        if not file.exists():
            measured = evaluate(payload, proof["folds"][fold], groups, plan["splits"][fold], fold, lane, registry, device)
            write_json(file, measured, freeze=True)
        gains[fold] = read_document(file)["fold_update_gain"]
        print(f"M07 A4 {METHOD} {lane} fold {fold} on {lock['cuda']['device_name']}", flush=True)
    write_json(directory / "summary.json", {"source": "M07", "task": "A4", "variant": VARIANT,
               "methods": [METHOD], "folds": gains}, freeze=True)


def publish(payload, root, plan):
    primary, replay = (root / lane for lane in LANES)
    if any((primary / name).read_bytes() != (replay / name).read_bytes() for name in RUN_FILES):
        raise ValueError("M07 B03 A4 independent H100 replay differs")
    lock = read_document(primary / "runtime-lock.json")
    summary = read_document(primary / "summary.json")
    folds = {fold: read_document(primary / name) for fold, name in zip(FOLDS, FOLD_METRICS, strict=True)}
    if lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"] or (
            summary["folds"] != {fold: row["fold_update_gain"] for fold, row in folds.items()}):
        raise ValueError("M07 B03 A4 requires all seven independently replayed H100 acquisition folds")
    values = [row["scores"][METHOD] for row in folds.values()]
    gains = [row["update_gain"] for row in values]
    statistics = {key: mean(row[key] for row in values) for key in (*VIEWS, "update_gain")}
    statistics.update(fold_sample_sd=stdev(gains), folds_improved=sum(gain > 0 for gain in gains))
    statistics["wins_vs_matched_persistence"] = {
        view: sum(row["scores"][METHOD][view] < row["scores"]["persistence"][view] for row in folds.values())
        for view in VIEWS}
    output = payload / "runs/M07"
    dataset = adapter()
    for lane, suffix in zip(LANES, ("", "-replay"), strict=True):
        destination = output / (FOLDER + suffix)
        with TemporaryDirectory(prefix=".m07-a4-b03-formal-", dir=root) as temporary:
            stage = Path(temporary)
            copyfile(root / "run-spec.json", stage / "run-spec.json")
            for name in RUN_FILES:
                copyfile(root / lane / name, stage / name)
            for fold in FOLDS:
                pointer = stage / f"fold-{fold}.json"
                write_json(pointer, {"task": "A4", "fold": int(fold),
                           "a1_fold": str(a1_run(payload, "B01", "primary") / pointer.name)})
                weight = a1_run(payload, METHOD, lane) / weight_name(METHOD, fold)
                if digest(weight) != plan["checkpoint_sha256"][lane][fold]:
                    raise ValueError(f"M07 B03 A4 weights changed before publication on {lane} fold {fold}")
                copyfile(weight, stage / weight.name)
                if lane == "primary":
                    check_interface(dataset, pointer, folds[fold]["acquisition"])
            if not destination.exists():
                stage.rename(destination)
            elif ({p.name for p in stage.iterdir()} != {p.name for p in destination.iterdir()}
                  or any(digest(p) != digest(destination / p.name) for p in stage.iterdir())):
                raise ValueError(f"Published M07 B03 A4 evidence differs at {destination}")
    write_json(output / "a4-b03-verification.json", {
        "source": "M07", "task": "A4", "variant": VARIANT, "method": METHOD, "runtime": lock["cuda"]["device_name"],
        "status": "h100_observation_update_replays_verified", "run_spec_sha256": digest(root / "run-spec.json"),
        "original_a4_receipt_sha256": plan["original_a4_receipt_sha256"], "reveal_minutes": plan["reveal_minutes"],
        "scored_windows": sum(row["scored_windows"] for row in folds.values()), "folds": folds, "fold_macro": statistics,
    }, freeze=True)
    print("Verified and published M07 B03 A4 on all seven H100 acquisition folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--phase", choices=(*LANES, "publish"), required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    root = payload / "pilot-runs/M07/a4-b03-origin-frame-v1"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, proof = freeze(payload, root)
        if args.phase == "publish":
            publish(payload, root, plan)
        else:
            run(payload, root, plan, proof, args.phase)


if __name__ == "__main__":
    main()
