"""Score an origin-frame reveal on the frozen S06 B06 fits and acquisition splits."""

import argparse
import fcntl
from importlib import metadata
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import torch

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_forecast import HORIZON, normalization
from biowm.prefix_models import load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import carry, paired
from biowm.s04_a4 import COUNTS, LANES, require_match, score_views
from scripts.run_acp_h100 import frozen_source_file


SOURCE = "S06"
METHOD = "B06"
FOLDS = ("1", "2", "3", "4")
VARIANT = "figure3_origin_frame_reveal"


def freeze(payload, baseline, runs, spec):
    primary, replay = runs
    for name in ("run-spec.json", "runtime-lock.json", "summary.json"):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"S06 independent A1 fits differ in {name}")
    original = read_document(primary / "run-spec.json")
    baseline_sha = digest(baseline / "run-spec.json")
    binding = ("file_sha256", "splits", "frame_minutes", "history_frames", "horizon_frames", "features",
               "stride_frames", "observation_rule", "visible_action_channels", "visible_context_keys")
    if ((original["source"], original["task"], original["variant"], original["methods"])
            != (SOURCE, "A1", spec["variant"], [METHOD]) or original["baseline_protocol_sha256"] != baseline_sha
            or any(original[key] != spec[key] for key in binding) or set(spec["splits"]) != set(FOLDS)):
        raise ValueError("S06 A4 requires the accepted dual-reporter prefix protocol")
    for name, expected in original["source_code_sha256"].items():
        frozen_source_file(name, expected, payload.parent)
    weights, metrics, references = {}, {}, {}
    for fold in FOLDS:
        descriptor = f"fold-{fold}.json"
        metric = f"{METHOD}.fold-{fold}.metrics.json"
        weight = f"{METHOD}.fold-{fold}.pt"
        if (any((run / descriptor).read_bytes() != (baseline / descriptor).read_bytes() for run in runs)
                or (primary / metric).read_bytes() != (replay / metric).read_bytes()
                or not equal_checkpoint(primary / weight, replay / weight)):
            raise ValueError(f"S06 A1 metrics, weights, or held-out acquisitions differ on fold {fold}")
        weights[fold] = {lane: digest(run / weight) for lane, run in zip(LANES, runs, strict=True)}
        metrics[fold] = digest(primary / metric)
        references[fold] = digest(baseline / f"fold-{fold}.metrics.json")
    project = Path(__file__).resolve().parents[1]
    code = (Path(__file__), *(project / "biowm" / name for name in (
            "s04_a4.py", "prefix_models.py", "prefix_forecast.py", "trajectory_models.py", "s02_observation_update.py")))
    return {"source": SOURCE, "task": "A4", "variant": VARIANT, "methods": [METHOD],
            "original_a1_variant": spec["variant"], "baseline_protocol_sha256": baseline_sha,
            "a1_fit_protocol_sha256": digest(primary / "run-spec.json"), "splits": spec["splits"],
            "history_frames": spec["history_frames"], "horizon_frames": spec["horizon_frames"],
            "reveal_minutes": spec["frame_minutes"], "refitted": False,
            "reference_a1_comparison_epsilon": torch.finfo(torch.float32).eps,
            "checkpoint_sha256": weights, "a1_metric_sha256": metrics, "a1_reference_sha256": references,
            "scoring_code_sha256": {path.name: digest(path) for path in code}}


def persistence(window):
    return {"point": carry(window, HORIZON)}


def score_fold(fold, run, baseline, plan, lane, groups, frame, device, registry):
    assignment = plan["splits"][fold]
    center, scale = normalization([group for group in groups if assignment[group.id] == "train"])
    weight = run / f"{METHOD}.fold-{fold}.pt"
    fitted = run / f"{METHOD}.fold-{fold}.metrics.json"
    reference = baseline / f"fold-{fold}.metrics.json"
    if (digest(weight), digest(fitted), digest(reference)) != (
            plan["checkpoint_sha256"][fold][lane], plan["a1_metric_sha256"][fold], plan["a1_reference_sha256"][fold]):
        raise ValueError(f"S06 A1 artifacts changed while scoring fold {fold}")
    saved = torch.load(weight, map_location="cpu", weights_only=True)
    expected = read_document(fitted)
    comparator = read_document(reference)
    binding = (int(fold), center.tolist(), scale.tolist())
    if ((saved["method"], saved["fold"], saved["feature_center"], saved["feature_scale"]) != (METHOD, *binding)
            or any(tuple(row[key] for key in ("fold", "train_center", "train_scale")) != binding
                   for row in (expected, comparator))):
        raise ValueError(f"S06 fold {fold} normalization must come from the fitted training acquisitions")
    model = registry.initialize_trajectory(METHOD, observations=len(center), actions=0, outputs=len(center)).to(device).eval()
    model.load_state_dict(saved["state_dict"])
    by_group = {}
    for group in (group for group in groups if assignment[group.id] == "test"):
        actual = {}
        ref_difference = None
        expected_groups = (expected["acquisition_scores"][group.id], comparator["acquisition_scores"][group.id])
        for (label, predictor), prior in zip(((METHOD, model), ("persistence", persistence)), expected_groups, strict=True):
            scores, revealed, counts = score_views(group, predictor, center, scale, frame, device, label)
            if any(counts[key] != prior[key] for key in COUNTS):
                raise ValueError(f"S06 {group.id} {label} changed the A1 scoring cohort")
            expected_metrics = prior["methods"][label]
            if label == METHOD:
                require_match(revealed, expected_metrics, f"S06 {group.id} {label}")
            else:
                epsilon = plan["reference_a1_comparison_epsilon"]
                if any(not isclose(value, expected_metrics[key], rel_tol=epsilon, abs_tol=epsilon)
                       for key, value in revealed.items()):
                    raise ValueError(f"S06 {group.id} H100 persistence differs from the established A1 reference")
                ref_difference = max(abs(value - expected_metrics[key]) for key, value in revealed.items())
            actual[label] = scores
        by_group[group.id] = {**counts, "scores": actual, "reference_a1_max_abs_difference": ref_difference}
    if set(by_group) != set(expected["acquisition_scores"]) or set(by_group) != set(comparator["acquisition_scores"]):
        raise ValueError(f"S06 A4 fold {fold} contains different acquisition dates than A1")
    scores = {label: paired(*(mean(row["scores"][label][view] for row in by_group.values())
                              for view in ("frozen", "updated"))) for label in (METHOD, "persistence")}
    return {"fold": int(fold), "acquisition_scores": by_group, "scores": scores,
            "scored_windows": sum(row["scored_windows"] for row in by_group.values()),
            "fold_update_gain": {name: values["update_gain"] for name, values in scores.items()}}


def verify(output):
    verified = {}
    for fold in FOLDS:
        name = f"fold-{fold}.metrics.json"
        first, replay = (output / lane / name for lane in LANES)
        if first.is_file() and replay.is_file():
            if first.read_bytes() != replay.read_bytes():
                raise ValueError(f"S06 A4 independent scoring differs on fold {fold}")
            verified[fold] = read_document(first)
    report = {"source": SOURCE, "task": "A4", "method": METHOD, "variant": VARIANT, "folds": verified,
              "status": "h100_candidate_replays_verified" if len(verified) == len(FOLDS) else "h100_candidate_incomplete",
              "run_spec_sha256": digest(output / "run-spec.json")}
    if len(verified) == len(FOLDS):
        gains = [row["scores"][METHOD]["update_gain"] for row in verified.values()]
        leads = [row["scores"]["persistence"]["updated"] - row["scores"][METHOD]["updated"] for row in verified.values()]
        report["fold_statistics"] = {"model_update_gain_mean": mean(gains), "model_update_gain_sample_sd": stdev(gains),
                                     "revealed_model_persistence_gain_mean": mean(leads),
                                     "revealed_model_persistence_gain_sample_sd": stdev(leads),
                                     "revealed_model_wins": sum(value > 0 for value in leads)}
    write_json(output / "verification.json", report)


def run(payload, selected):
    root = payload / "runs" / SOURCE
    baseline = root / "a1-figure3-v1"
    primary = root / f"a1-figure3-{METHOD}-h100-v1"
    runs = primary, primary.with_name(f"{primary.name}-replay")
    registry = Registry.load()
    spec, groups, _, frame = load_frozen(registry, baseline, payload / "data/manifests/S06.json")
    plan = freeze(payload, baseline, runs, spec)
    device, lock = runtime_lock(METHOD, "cuda")
    accepted = read_document(primary / "runtime-lock.json")
    lock["packages"].update({name: metadata.version(name) for name in accepted["packages"].keys() - lock["packages"].keys()})
    if lock != accepted:
        raise ValueError("S06 A4 requires the fitted deterministic H100 environment")
    output = payload / "pilot-runs/S06/a4-origin-frame-b06-h100-v1"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(output / "run-spec.json", plan, freeze=True)
        write_json(output / "runtime-lock.json", lock, freeze=True)
        for lane, fitted in zip(LANES, runs, strict=True):
            lane_root = output / lane
            lane_root.mkdir(exist_ok=True)
            for fold in (selected,) if selected else FOLDS:
                path = lane_root / f"fold-{fold}.metrics.json"
                if not path.is_file():
                    result = score_fold(fold, fitted, baseline, plan, lane, groups, frame, device, registry)
                    write_json(path, result, freeze=True)
                print(f"S06 A4 B06 {lane} fold {fold}: {read_document(path)['scores']}", flush=True)
        verify(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--fold", choices=FOLDS)
    args = parser.parse_args()
    run(args.payload.resolve(), args.fold)


if __name__ == "__main__":
    main()
