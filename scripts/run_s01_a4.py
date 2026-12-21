"""Score frozen S01 fits and matched persistence by published replicate on H100."""

import argparse
from dataclasses import replace
import fcntl
from importlib import metadata
from math import isclose
from pathlib import Path
from shutil import copyfile
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from biowm import a4_missing_methods, s01_a4
from biowm.bergen_benchmark import EPOCHS, SEED, write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_forecast import normalization
from biowm.prefix_models import BATCH_SIZE, load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import paired
from biowm.s04_a4 import COUNTS, score_views
from scripts import run_grouped_a4_followup, run_s06_a4


SOURCE = "S01"
METHODS = ("B01", "B02", "B03", "B04", "B05", "B06", "B08")
LANES = a4_missing_methods.LANES
RECORDS = "condition_replicate_scores"


def code_fingerprints():
    project = Path(__file__).resolve().parents[1]
    score = ("a4_missing_methods", "m07_b08_a4", "prefix_forecast", "prefix_models", "s01_a4", "s01_benchmark",
             "s02_observation_update", "s04_a4", "trajectory_models")
    paths = (Path(__file__), Path(run_grouped_a4_followup.__file__), Path(run_s06_a4.__file__),
             *(project / "biowm" / f"{name}.py" for name in score))
    return {path.name: digest(path) for path in paths}


def run_folds(folder, plan, groups, lock, label, measure):
    accepted = {}
    write_json(folder / "run-spec.json", plan, freeze=True)
    for lane in LANES:
        output = folder / lane
        output.mkdir(exist_ok=True)
        write_json(output / "runtime-lock.json", lock, freeze=True)
        totals = {}
        for fold, split in plan["splits"].items():
            path = output / f"fold-{fold}.metrics.json"
            if not path.is_file():
                train = [group for group in groups if split[group.id] == "train"]
                test = [group for group in groups if split[group.id] == "test"]
                if len(test) != 48 or {group.replicate for group in test} != {int(fold)}:
                    raise ValueError(f"S01 fold {fold} must hold out one entire published replicate")
                print(f"S01 A4 {label} {lane} fold {fold} on {lock['cuda']['device_name']}", flush=True)
                write_json(path, measure(lane, fold, train, test), freeze=True)
            row = read_document(path)
            if lane == "primary":
                accepted[fold] = row
            elif path.read_bytes() != (folder / "primary" / path.name).read_bytes():
                raise ValueError(f"S01 {label} independent H100 scores differ on fold {fold}")
            totals[fold] = row["fold_update_gain"]
        write_json(output / "summary.json", {"source": SOURCE, "task": "A4", "variant": s01_a4.VARIANT,
                   "methods": [label], "folds": totals}, freeze=True)
    return accepted


def prepare_reference(baseline, fold, train, test, common, device):
    original = baseline / f"fold-{fold}.metrics.json"
    if digest(original) != common["a1_reference_sha256"][fold]:
        raise ValueError(f"S01 A1 persistence changed on fold {fold}")
    prior = read_document(original)[RECORDS]
    if set(prior) != {group.id for group in test}:
        raise ValueError(f"S01 A1 persistence membership changed on fold {fold}")
    center, scale = normalization(train)
    rows = {}
    for group in test:
        before = prior[group.id]
        gains, revealed, counts = score_views(group, run_s06_a4.persistence, center, scale,
                                               common["reveal_minutes"], device, "persistence")
        expected = before["methods"]["persistence"]
        epsilon = common["reference_a1_comparison_epsilon"]
        if (any(counts[k] != before[k] for k in COUNTS)
                or any(not isclose(revealed[key], expected[key], rel_tol=epsilon, abs_tol=epsilon) for key in revealed)):
            raise ValueError(f"S01 {group.id} persistence does not reproduce the A1 cohort and scores")
        rows[group.id] = {**counts, "scores": {"persistence": gains}}
    gains = paired(*(mean(row["scores"]["persistence"][view] for row in rows.values()) for view in ("frozen", "updated")))
    return {"fold": int(fold), "acquisition": f"release-replicate-{fold}", RECORDS: rows,
            **{key: sum(row[key] for row in rows.values()) for key in COUNTS},
            "scores": {"persistence": gains}, "fold_update_gain": {"persistence": gains["update_gain"]}}


def register_reference(runs, baseline, candidate, rows, proof):
    dataset = s01_a4.adapter()
    with TemporaryDirectory(prefix=".s01-a4-reference-", dir=runs) as folder:
        stage = Path(folder)
        for lane in LANES:
            suffix = "" if lane == "primary" else "-replay"
            lane_folder = stage / f"a4-origin-frame-persistence-h100-v1{suffix}"
            lane_folder.mkdir()
            copyfile(candidate / "run-spec.json", lane_folder / "run-spec.json")
            names = ("runtime-lock.json", "summary.json", *(f"fold-{fold}.metrics.json" for fold in rows))
            for name in names:
                copyfile(candidate / lane / name, lane_folder / name)
            for fold, row in rows.items():
                name = f"fold-{fold}.json"
                descriptor = lane_folder / name
                write_json(descriptor, {"task": "A4", "fold": int(fold), "a1_fold": str(baseline / name)})
                if lane == "primary":
                    hidden, full, truth = next(dataset.paired_examples(descriptor, "test"))
                    if (replace(full, observations=hidden.observations) != hidden
                            or hidden.observations != full.observations[:-1] or full.observations[-1].available_at != full.origin
                            or full.targets_at != truth.targets_at or truth.independent_unit_id not in row[RECORDS]
                            or full.actions or full.background):
                        raise ValueError(f"S01 paired interface changed beyond origin-frame visibility on fold {fold}")
        for source in stage.iterdir():
            target = runs / source.name
            if target.exists():
                if ({p.name for p in source.iterdir()} != {p.name for p in target.iterdir()}
                        or any(digest(p) != digest(target / p.name) for p in source.iterdir())):
                    raise ValueError(f"Existing S01 persistence evidence differs at {target}")
            else:
                source.rename(target)
    write_json(runs / "a4-persistence-verification.json", read_document(proof), freeze=True)


def bind_fit(method, baseline, common, reference, proof):
    first = baseline if method == "B01" else baseline.with_name(f"a1-prefix-{method}-h100-v1")
    replay = first.with_name(first.name + "-replay")
    spec, original = (read_document(folder / "run-spec.json") for folder in (first, baseline))
    binding = ("source", "task", "variant", "file_sha256", "splits", "frame_minutes", "history_frames", "horizon_frames",
               "visible_action_channels", "visible_context_keys", "observation_rule", "stride_frames")
    if (any(spec[key] != original[key] for key in binding) or method not in spec["methods"]
            or (method != "B01" and spec["baseline_protocol_sha256"] != common["baseline_protocol_sha256"])):
        raise ValueError(f"S01 {method} has a different A1 fitting protocol")
    if method == "B08" and tuple(spec["training"][k] for k in ("seed", "batch_size", "epochs")) != (SEED, BATCH_SIZE, EPOCHS):
        raise ValueError("S01 B08 must use the original evaluation random stream")
    shared = ["run-spec.json", "runtime-lock.json", "summary.json"]
    weights, metrics, refs = {lane: {} for lane in LANES}, {}, {}
    for fold in common["splits"]:
        descriptor = f"fold-{fold}.json"
        metric = run_grouped_a4_followup.metric_name(method, fold)
        weight = f"{method}.fold-{fold}.pt"
        shared.extend((descriptor, metric))
        if ((first / descriptor).read_bytes() != (baseline / descriptor).read_bytes()
                or not equal_checkpoint(first / weight, replay / weight)):
            raise ValueError(f"S01 {method} A1 checkpoints or holdouts differ on fold {fold}")
        for lane, folder in zip(LANES, (first, replay), strict=True):
            weights[lane][fold] = digest(folder / weight)
        metrics[fold] = digest(first / metric)
        refs[fold] = digest(reference / "primary" / f"fold-{fold}.metrics.json")
    if any((first / name).read_bytes() != (replay / name).read_bytes() for name in shared):
        raise ValueError(f"S01 {method} A1 replay records differ")
    old = read_document(first / "runtime-lock.json")
    device, lock = runtime_lock(method, "cuda")
    lock["packages"].update({name: metadata.version(name) for name in old["packages"].keys() - lock["packages"].keys()})
    if (method == "B01" and (old["device"] != "cpu" or any(lock[k] != old[k] for k in ("python", "packages", "torch_threads")))) or (
            method != "B01" and lock != old):
        raise ValueError(f"S01 {method} evaluation runtime differs from the stored fit")
    plan = {**common, "methods": [method], "checkpoint_sha256": weights, "a1_metrics_sha256": metrics,
            "a1_fitting_device": old["device"], "a1_fit_spec_sha256": digest(first / "run-spec.json"),
            "reference_receipt_sha256": digest(proof), "reference_fold_sha256": refs,
            "rng_policy": "Share evaluation draws from the original A1 stream." if method == "B08" else "Deterministic"}
    return (first, replay), device, lock, plan


def score_method(folder, baseline, groups, registry, common, reference, rows, proof, method):
    fits, device, lock, plan = bind_fit(method, baseline, common, reference, proof)
    fit_by_lane = dict(zip(LANES, fits, strict=True))

    def measure(lane, fold, train, test):
        fit = fit_by_lane[lane]
        expected = fit / run_grouped_a4_followup.metric_name(method, fold)
        weight = fit / f"{method}.fold-{fold}.pt"
        comparator = reference / lane / f"fold-{fold}.metrics.json"
        if (digest(expected) != plan["a1_metrics_sha256"][fold] or digest(weight) != plan["checkpoint_sha256"][lane][fold]
                or digest(comparator) != plan["reference_fold_sha256"][fold] or read_document(comparator) != rows[fold]):
            raise ValueError(f"S01 {method} fit or matched reference changed on fold {fold}")
        row = run_grouped_a4_followup.score_fold(
            SOURCE, method, fold, fit, train, test, {**rows[fold], "acquisition_scores": rows[fold][RECORDS]},
            {"acquisition_scores": read_document(expected)[RECORDS]}, common["reveal_minutes"], device, registry)
        row[RECORDS] = row.pop("acquisition_scores")
        return row

    run_folds(folder, plan, groups, lock, method, measure)
    return fits, plan


def run(payload):
    baseline = payload / "runs/S01/a1-prefix-v1"
    registry = Registry.load()
    spec, groups, splits, frame = load_frozen(registry, baseline, payload / "data/manifests/S01.json")
    root = payload / "pilot-runs/S01/a4-origin-frame-h100-v1"
    root.mkdir(parents=True, exist_ok=True)
    common = {"source": SOURCE, "task": "A4", "variant": s01_a4.VARIANT, "conversion": s01_a4.CONVERSION,
              "splits": splits, "reveal_minutes": frame, "history_frames": spec["history_frames"],
              "horizon_frames": spec["horizon_frames"], "aggregation": "48 recordings per held-out released replicate",
              "baseline_protocol_sha256": digest(baseline / "run-spec.json"), "scoring_code_sha256": code_fingerprints(),
              "reference_a1_comparison_epsilon": torch.finfo(torch.float32).eps,
              "a1_reference_sha256": {fold: digest(baseline / f"fold-{fold}.metrics.json") for fold in splits}}
    with (root / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        device, lock = runtime_lock("persistence", "cuda")
        reference = root / "persistence"
        reference.mkdir(exist_ok=True)
        rows = run_folds(reference, {**common, "methods": ["persistence"]}, groups, lock, "persistence",
                         lambda _lane, fold, train, test: prepare_reference(baseline, fold, train, test, common, device))
        proof = reference / "verification.json"
        write_json(proof, {"source": SOURCE, "task": "A4", "method": "persistence", "variant": s01_a4.VARIANT,
                           "status": "h100_observation_update_replays_verified", "run_spec_sha256": digest(reference / "run-spec.json"),
                           "scored_windows": sum(row["scored_windows"] for row in rows.values()), "folds": rows}, freeze=True)
        bindings = {}
        for method in METHODS:
            folder = root / method
            folder.mkdir(exist_ok=True)
            bindings[method] = score_method(folder, baseline, groups, registry, common, reference, rows, proof, method)
        register_reference(baseline.parent, baseline, reference, rows, proof)
        for method, (fits, plan) in bindings.items():
            a4_missing_methods.publish(payload, root / method, baseline.parent, baseline, fits, plan, SOURCE, method, "a4-origin-frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    args = parser.parse_args()
    run(args.payload.resolve())


if __name__ == "__main__":
    main()
