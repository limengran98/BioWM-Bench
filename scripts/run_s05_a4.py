"""Replay S05 origin-frame scoring by imaging acquisition on H100."""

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

from biowm import a4_missing_methods, s05_a4
from biowm.bergen_benchmark import EPOCHS, SEED, write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_forecast import normalization
from biowm.prefix_models import BATCH_SIZE, load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import paired
from biowm.s04_a4 import COUNTS, score_views
from scripts import run_grouped_a4_followup, run_m05_a4, run_s06_a4


SOURCE = "S05"
METHODS = ("B01", "B02", "B03", "B04", "B05", "B06", "B08")
LANES = a4_missing_methods.LANES
WELL_COUNTS = (*COUNTS, "hidden_no_previous_observation")
REFERENCE_EPS = torch.finfo(torch.float32).eps


def fold_metrics(fold, test, wells, labels):
    """Keep well diagnostics and use acquisitions for the fold average."""
    def aggregate(rows, keys):
        return {name: paired(*(mean(row["scores"][name][view] for row in rows) for view in ("frozen", "updated")))
                for name in keys}

    groups = {}
    for name in sorted({well.replicate for well in test}):
        members = [well for well in test if well.replicate == name]
        if len(members) != 6 or len({well.acquisition for well in members}) != 1:
            raise ValueError(f"S05 fold {fold} does not keep the six wells of {name} together")
        rows = [wells[well.id] for well in members]
        groups[name] = {"acquisition": members[0].acquisition, "scores": aggregate(rows, labels),
                        **{key: sum(row[key] for row in rows) for key in WELL_COUNTS}}
    if len(groups) != 4 or len({row["acquisition"] for row in groups.values()}) != 4:
        raise ValueError(f"S05 fold {fold} requires four distinct held-out acquisitions")
    scores = aggregate(list(groups.values()), labels)
    return {"fold": int(fold), "acquisition": f"release-replicate-{fold}", "well_scores": wells,
            "acquisition_scores": groups, "scores": scores,
            **{key: sum(row[key] for row in groups.values()) for key in WELL_COUNTS},
            "fold_update_gain": {name: score["update_gain"] for name, score in scores.items()}}


def run_folds(root, plan, groups, lock, label, measure):
    primary = {}
    write_json(root / "run-spec.json", plan, freeze=True)
    for lane in LANES:
        folder = root / lane
        folder.mkdir(exist_ok=True)
        write_json(folder / "runtime-lock.json", lock, freeze=True)
        totals = {}
        for fold, assignments in plan["splits"].items():
            path = folder / f"fold-{fold}.metrics.json"
            if not path.is_file():
                train = [well for well in groups if assignments[well.id] == "train"]
                test = [well for well in groups if assignments[well.id] == "test"]
                print(f"S05 A4 {label} {lane} fold {fold} on {lock['cuda']['device_name']}", flush=True)
                write_json(path, measure(lane, fold, train, test), freeze=True)
            row = read_document(path)
            if lane == "primary":
                primary[fold] = row
            elif path.read_bytes() != (root / "primary" / path.name).read_bytes():
                raise ValueError(f"S05 {label} independent H100 scores differ on fold {fold}")
            totals[fold] = row["fold_update_gain"]
        write_json(folder / "summary.json", {"source": SOURCE, "task": "A4", "variant": s05_a4.VARIANT,
                   "methods": [label], "folds": totals}, freeze=True)
    return primary


def score_reference(baseline, fold, train, test, common, cohort, device):
    source = baseline / f"fold-{fold}.metrics.json"
    if digest(source) != common["a1_reference_sha256"][fold]:
        raise ValueError(f"S05 A1 persistence changed on fold {fold}")
    historical = read_document(source)
    previous = historical["well_scores"]
    if set(previous) != {well.id for well in test}:
        raise ValueError(f"S05 A1 persistence holdout changed on fold {fold}")
    center, scale = normalization(train)
    scores = {}
    for well in test:
        views, full, counts = score_views(well, run_s06_a4.persistence, center, scale,
                                           common["reveal_minutes"], device, "persistence")
        saved = previous[well.id]
        if (any(counts[key] != saved[key] for key in COUNTS)
                or counts["scored_windows"] != cohort[well.id]["scored_windows"]
                or any(not isclose(value, saved["methods"]["persistence"][key], rel_tol=REFERENCE_EPS, abs_tol=REFERENCE_EPS)
                       for key, value in full.items())):
            raise ValueError(f"S05 persistence does not reproduce A1 on well {well.id}")
        scores[well.id] = {**counts, "scores": {"persistence": views},
                           "hidden_no_previous_observation": cohort[well.id]["hidden_no_previous_observation"]}
    return fold_metrics(fold, test, scores, ("persistence",))


def bind_fit(method, baseline, spec, common, reference, receipt):
    first = baseline if method == "B01" else baseline.with_name(f"a1-prefix-{method}-h100-v1")
    replay = first.with_name(first.name + "-replay")
    fit = read_document(first / "run-spec.json")
    fields = ("source", "task", "variant", "archive_sha256", "features", "splits", "frame_minutes", "history_frames",
              "horizon_frames", "visible_action_channels", "visible_context_keys", "observation_rule", "stride_frames")
    if (any(fit[k] != spec[k] for k in fields) or method not in fit["methods"]
            or (method != "B01" and fit["baseline_protocol_sha256"] != common["baseline_protocol_sha256"])):
        raise ValueError(f"S05 {method} does not share the frozen A1 plan")
    if method == "B08" and tuple(fit["training"][k] for k in ("seed", "batch_size", "epochs")) != (SEED, BATCH_SIZE, EPOCHS):
        raise ValueError("S05 B08 must share the original A1 evaluation random stream")
    same = ["run-spec.json", "runtime-lock.json", "summary.json"]
    hashes, metrics, refs = {lane: {} for lane in LANES}, {}, {}
    for fold in common["splits"]:
        name = f"fold-{fold}.json"
        metric = run_grouped_a4_followup.metric_name(method, fold)
        weight = f"{method}.fold-{fold}.pt"
        same.extend((metric, name))
        if ((first / name).read_bytes() != (baseline / name).read_bytes()
                or not equal_checkpoint(first / weight, replay / weight)):
            raise ValueError(f"S05 {method} A1 weights or held-out membership differ on fold {fold}")
        for lane, folder in zip(LANES, (first, replay), strict=True):
            hashes[lane][fold] = digest(folder / weight)
        metrics[fold] = digest(first / metric)
        refs[fold] = digest(reference / "primary" / f"fold-{fold}.metrics.json")
    if any((first / name).read_bytes() != (replay / name).read_bytes() for name in same):
        raise ValueError(f"S05 {method} A1 independent fold evidence differs")
    device, lock = runtime_lock(method, "cuda")
    historical = read_document(first / "runtime-lock.json")
    lock["packages"].update({name: metadata.version(name) for name in historical["packages"].keys() - lock["packages"].keys()})
    compatible = (historical["device"] == "cpu" and all(historical[key] == lock[key]
                  for key in ("packages", "python", "torch_threads"))) if method == "B01" else historical == lock
    if not compatible:
        raise ValueError(f"S05 {method} requires the original fitting environment")
    plan = {**common, "methods": [method], "checkpoint_sha256": hashes, "a1_metrics_sha256": metrics,
            "a1_fitting_device": historical["device"], "a1_fit_spec_sha256": digest(first / "run-spec.json"),
            "reference_receipt_sha256": digest(receipt), "reference_fold_sha256": refs,
            "rng_policy": "Share evaluation draws from the original A1 stream." if method == "B08" else "Deterministic"}
    return (first, replay), device, lock, plan


def score_fit(fit, lane, fold, train, test, reference, rows, plan, device, registry, method):
    metric = fit / run_grouped_a4_followup.metric_name(method, fold)
    weight = fit / f"{method}.fold-{fold}.pt"
    ref = reference / lane / f"fold-{fold}.metrics.json"
    if (digest(metric) != plan["a1_metrics_sha256"][fold] or digest(weight) != plan["checkpoint_sha256"][lane][fold]
            or digest(ref) != plan["reference_fold_sha256"][fold] or read_document(ref) != rows[fold]):
        raise ValueError(f"S05 {method} changed its frozen evidence on fold {fold}")
    historical = read_document(metric)
    comparator = rows[fold]
    scored = run_grouped_a4_followup.score_fold(
        SOURCE, method, fold, fit, train, test, {**comparator, "acquisition_scores": comparator["well_scores"]},
        {"acquisition_scores": historical["well_scores"]}, plan["reveal_minutes"], device, registry)
    wells = scored["acquisition_scores"]
    for name, row in wells.items():
        row["hidden_no_previous_observation"] = comparator["well_scores"][name]["hidden_no_previous_observation"]
    result = fold_metrics(fold, test, wells, (method, "persistence"))
    eps = REFERENCE_EPS if method == "B01" else 1e-12
    if (not isclose(result["scores"][method]["updated"], historical["fold_nmae"][method], rel_tol=0, abs_tol=eps)
            or any(result["acquisition_scores"][name]["scores"]["persistence"] != row["scores"]["persistence"]
                   for name, row in comparator["acquisition_scores"].items())):
        raise ValueError(f"S05 {method} acquisition aggregation differs from frozen evidence in fold {fold}")
    evidence = {k: v for k, v in scored.items() if k.startswith("rng_") or k == "a1_revealed_max_abs_difference"}
    return {**result, **evidence}


def register_reference(baseline, root, rows, receipt):
    with TemporaryDirectory(prefix=".s05-a4-reference-", dir=baseline.parent) as temporary:
        stage = Path(temporary)
        for lane in LANES:
            suffix = "" if lane == "primary" else "-replay"
            folder = stage / f"a4-origin-frame-persistence-h100-v1{suffix}"
            folder.mkdir()
            copyfile(root / "run-spec.json", folder / "run-spec.json")
            for name in ("runtime-lock.json", "summary.json", *(f"fold-{fold}.metrics.json" for fold in rows)):
                copyfile(root / lane / name, folder / name)
            for fold in rows:
                name = f"fold-{fold}.json"
                pointer = folder / name
                write_json(pointer, {"task": "A4", "fold": int(fold), "a1_fold": str(baseline / name)})
                if lane == "primary":
                    hidden, full, truth = next(s05_a4.adapter().paired_examples(pointer, "test"))
                    reveal = full.observations[len(hidden.observations):]
                    if (hidden != replace(full, observations=hidden.observations) or len(reveal) != len(full.target_features)
                            or any(obs.available_at != full.origin for obs in reveal) or full.targets_at != truth.targets_at
                            or truth.independent_unit_id not in rows[fold]["acquisition_scores"] or full.actions or full.background):
                        raise ValueError(f"S05 fold {fold} differs beyond the origin-frame measurements")
        for folder in sorted(stage.iterdir()):
            target = baseline.parent / folder.name
            if not target.exists():
                folder.rename(target)
            elif ({path.name for path in target.iterdir()} != {path.name for path in folder.iterdir()}
                  or any(digest(path) != digest(target / path.name) for path in folder.iterdir())):
                raise ValueError(f"Existing S05 matched persistence evidence differs at {target}")
    write_json(baseline.parent / "a4-persistence-verification.json", read_document(receipt), freeze=True)


def run(payload):
    baseline = payload / "runs/S05/a1-prefix-v1"
    registry = Registry.load()
    spec, training_groups, splits, frame = load_frozen(registry, baseline, payload / "data/manifests/S05.json")
    groups = [replace(well, id=str(well.id)) for well in training_groups]
    replay = baseline.with_name(baseline.name + "-replay")
    names = ("run-spec.json", "runtime-lock.json", "summary.json", *(f"fold-{fold}.metrics.json" for fold in splits))
    if any((baseline / name).read_bytes() != (replay / name).read_bytes() for name in names):
        raise ValueError("S05 A1 persistence must have a matching independent replay")
    adapter = Path(s05_a4.__file__)
    sources = ("a4_missing_methods", "m07_b08_a4", "prefix_forecast", "prefix_models", "s02_observation_update",
               "s04_a4", "s05_benchmark", "trajectory_models")
    code = (Path(__file__), adapter, Path(run_grouped_a4_followup.__file__), Path(run_m05_a4.__file__),
            Path(run_s06_a4.__file__), *(adapter.with_name(f"{name}.py") for name in sources))
    common = {"source": SOURCE, "task": "A4", "variant": s05_a4.VARIANT, "conversion": s05_a4.CONVERSION,
              "splits": splits, "history_frames": spec["history_frames"], "horizon_frames": spec["horizon_frames"],
              "reveal_minutes": frame, "baseline_protocol_sha256": digest(baseline / "run-spec.json"),
              "aggregation": "windows/cells/wells/acquisitions/folds", "reference_a1_comparison_epsilon": REFERENCE_EPS,
              "scoring_code_sha256": {file.name: digest(file) for file in code},
              "a1_reference_sha256": {fold: digest(baseline / f"fold-{fold}.metrics.json") for fold in splits}}
    root = payload / "pilot-runs/S05/a4-origin-frame-h100-v1"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        reference = root / "persistence"
        reference.mkdir(exist_ok=True)
        cohort = run_m05_a4.history_counts(groups)
        device, lock = runtime_lock("persistence", "cuda")
        lock["packages"]["h5py"] = metadata.version("h5py")
        rows = run_folds(reference, {**common, "methods": ["persistence"]}, groups, lock, "persistence",
                         lambda _lane, fold, train, test: score_reference(baseline, fold, train, test, common, cohort, device))
        receipt = reference / "verification.json"
        write_json(receipt, {"source": SOURCE, "task": "A4", "method": "persistence", "variant": s05_a4.VARIANT,
                            "status": "h100_observation_update_replays_verified", "run_spec_sha256": digest(reference / "run-spec.json"),
                            **{key: sum(row[key] for row in rows.values()) for key in WELL_COUNTS}, "folds": rows}, freeze=True)
        bindings = {}
        for method in METHODS:
            folder = root / method
            folder.mkdir(exist_ok=True)
            fits, device, lock, plan = bind_fit(method, baseline, spec, common, reference, receipt)
            by_lane = dict(zip(LANES, fits, strict=True))
            run_folds(folder, plan, groups, lock, method,
                      lambda lane, fold, train, test: score_fit(by_lane[lane], lane, fold, train, test, reference,
                                                               rows, plan, device, registry, method))
            bindings[method] = fits, plan
        register_reference(baseline, reference, rows, receipt)
        for method, (fits, plan) in bindings.items():
            a4_missing_methods.publish(payload, root / method, baseline.parent, baseline, fits, plan, SOURCE, method, "a4-origin-frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    args = parser.parse_args()
    run(args.payload.resolve())


if __name__ == "__main__":
    main()
