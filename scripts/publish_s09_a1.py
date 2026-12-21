"""Verify and copy the frozen S09 H100 evidence into the formal run layout."""

import argparse
import fcntl
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.s02_benchmark import digest
from biowm.s09_benchmark import S09


BASELINE = "a1-cancer-prefilter-v1"
RUNS = {
    "a1-b01-b03-h100-v1": ("B01", "B03"), "a1-b02-h100-v1": ("B02",),
    "a1-b04-b05-h100-v1": ("B04", "B05"), "a1-b06-h100-v1": ("B06",),
    "a1-b07-h100-v1": ("B07",), "a1-b08-h100-v1": ("B08",),
}


def accepted_protocol(payload, pilot):
    manifests = payload / "data/manifests"
    manifest = manifests / "S09.json"
    acquisition = read_document(manifests / "S09.completion-verification.json")
    if acquisition["status"] != "acquired" or {row["file"] for row in acquisition["files"]} != {
            "Data_files.zip", "SourceData.zip"} or any(not row["zip_members_crc_verified"] for row in acquisition["files"]):
        raise ValueError("S09 requires both verified archive receipts")
    files = {row["file"]: row for row in read_document(manifest)["files"]}
    for row in acquisition["files"]:
        if files[row["file"]]["sha256"] != row["sha256"] or files[row["file"]]["bytes"] != row["bytes"]:
            raise ValueError("S09 acquisition manifest and completed ZIP receipt differ")
    baseline = pilot / BASELINE / "run-spec.json"
    spec = read_document(baseline)
    adapter = S09()
    cards = []
    cohort = {}
    for fold in spec["splits"]:
        pointer = baseline.with_name(f"fold-{fold}.json")
        card = adapter.data_card(pointer)
        task = adapter.task_card(pointer, "A1", adapter.variant)
        if Path(read_document(pointer)["acquisition_manifest"]).resolve() != manifest or task.target_type != "trajectory":
            raise ValueError(f"S09 fold {fold} is bound to a different archive or task")
        cards.append(card.counts)
        row = read_document(baseline.with_name(f"fold-{fold}.metrics.json"))
        held_out, = (name for name, role in spec["splits"][fold].items() if role == "test")
        cohort[fold] = {**{key: row["acquisition_scores"][held_out][key]
                           for key in ("scored_windows", "scored_cells", "windows_without_truth")},
                        "train_center": row["train_center"], "train_scale": row["train_scale"]}
    if set(cohort) != {"1", "2", "3"} or len(set(cards)) != 1:
        raise ValueError("S09 acceptance requires the same acquisition counts across all three folds")
    return manifest, baseline, spec, cohort, cards[0]


def check_run(trial, baseline, spec, cohort, methods):
    fixed = read_document(trial / "run-spec.json")
    runtime = read_document(trial / "runtime-lock.json")
    summary = read_document(trial / "summary.json")
    protected = ("source", "task", "track", "variant", "version", "conversion", "license", "splits", "file_sha256",
                 "observation_rule", "frame_minutes", "history_frames", "horizon_frames", "stride_frames",
                 "features", "visible_action_channels", "visible_context_keys")
    if (any(fixed[key] != spec[key] for key in protected) or fixed["baseline_sha256"] != digest(baseline) or
            tuple(fixed["methods"]) != (*methods, "persistence") or set(summary["folds"]) != set(cohort) or
            runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"] or
            not runtime["deterministic_algorithms"]):
        raise ValueError(f"S09 H100 proof differs from the frozen split in {trial}")
    checked = {}
    for fold, metadata in cohort.items():
        row = read_document(trial / f"fold-{fold}.metrics.json")
        scores = row["normalized_mae"]
        if (row != summary["folds"][fold] or set(scores) != set(fixed["methods"]) or
                any(not isfinite(value) for value in scores.values()) or
                any(row[key] != metadata[key] for key in ("scored_windows", "scored_cells", "windows_without_truth"))):
            raise ValueError(f"S09 H100 scoring cohort differs in {trial}, fold {fold}")
        weights = torch.load(trial / f"fold-{fold}.pt", map_location="cpu", weights_only=True)
        if set(weights) != set(methods) or any(not weights[method] or any(not torch.isfinite(t).all()
                for t in weights[method].values()) for method in methods):
            raise ValueError(f"S09 H100 checkpoint differs in {trial}, fold {fold}")
        checked[fold] = ({"fold": int(fold), "fold_nmae": scores, **metadata}, weights)
    return fixed, runtime, checked


def publish_trial(pilot, destination, trial, checked, manifest, baseline, methods):
    spec, runtime, folds = checked
    registered = [*methods, "persistence"] if trial.name.removesuffix("-replay") == next(iter(RUNS)) else list(methods)
    with TemporaryDirectory(prefix=".s09-publish-", dir=pilot) as directory:
        staged = Path(directory) / trial.name
        staged.mkdir()
        write_json(staged / "run-spec.json", {**spec, "baseline_protocol_sha256": digest(baseline)})
        write_json(staged / "runtime-lock.json", runtime)
        for fold, (metrics, weights) in folds.items():
            write_json(staged / f"fold-{fold}.json", {"fold": int(fold), "acquisition_manifest": str(manifest)})
            write_json(staged / f"fold-{fold}.metrics.json", metrics)
            for method, state in weights.items():
                torch.save(state, staged / f"{method}.fold-{fold}.pt")
        write_json(staged / "summary.json", {"source": "S09", "task": "A1", "variant": spec["variant"],
                   "methods": registered, "folds": {fold: row["fold_nmae"] for fold, (row, _) in folds.items()}})
        if not destination.exists():
            staged.rename(destination)
            return
        expected = {path.name for path in staged.iterdir()}
        if expected != {path.name for path in destination.iterdir()}:
            raise ValueError(f"Existing S09 evidence files differ in {destination}")
        for path in staged.iterdir():
            original = destination / path.name
            matches = equal_checkpoint(path, original) if path.suffix == ".pt" else path.read_bytes() == original.read_bytes()
            if not matches:
                raise ValueError(f"Existing S09 evidence differs in {original}")


def publish(payload):
    pilot = payload / "pilot-runs/S09"
    output = payload / "runs/S09"
    manifest, baseline, spec, cohort, counts = accepted_protocol(payload, pilot)
    output.mkdir(parents=True, exist_ok=True)
    approved, pending = [], []
    for name, methods in RUNS.items():
        primary = pilot / name
        first = check_run(primary, baseline, spec, cohort, methods)
        replay = primary.with_name(name + "-replay")
        repeated = None
        if (replay / "summary.json").is_file():
            repeated = check_run(replay, baseline, spec, cohort, methods)
            if (first[:2] != repeated[:2] or any(first[2][fold][0] != repeated[2][fold][0] or
                    not equal_checkpoint(primary / f"fold-{fold}.pt", replay / f"fold-{fold}.pt") for fold in cohort)):
                raise ValueError(f"S09 independent replay differs for {name}")
            approved.extend(methods)
        else:
            pending.extend(methods)
        publish_trial(pilot, output / name, primary, first, manifest, baseline, methods)
        if repeated is not None:
            publish_trial(pilot, output / replay.name, replay, repeated, manifest, baseline, methods)
        print(f"Indexed S09 H100 evidence for {', '.join(methods)}, independent replay {repeated is not None}", flush=True)
    write_json(output / "a1-acceptance.json", {"source": "S09", "task": "A1", "variant": spec["variant"],
               "version": spec["version"], "baseline_protocol_sha256": digest(baseline), "member_sha256": spec["file_sha256"],
               "acquisition_manifest_sha256": digest(manifest), "independent_replicates": counts.independent_experiments,
               "source_tracks": counts.cells, "sample_wells": counts.samples, "prediction_windows": counts.prediction_windows,
               "scored_windows": sum(row["scored_windows"] for row in cohort.values()),
               "h100_independent_replay": sorted(approved), "h100_scored_replay_pending": sorted(pending)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    with (payload / "pilot-runs/S09/.formal-a1-publish.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(payload)


if __name__ == "__main__":
    main()
