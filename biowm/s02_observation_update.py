"""Evaluate a five-minute observation reveal at the unchanged S02 forecast origin."""

import argparse
import fcntl
from importlib import metadata
from math import isclose
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch

from . import s02_benchmark as source, s02_models
from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .metrics import error_gain
from .prefix_models import BATCH_SIZE, runtime_lock
from .registry import Registry
from .s02_a4_adapter import CONVERSION, REVEAL_MINUTES, VARIANT, adapter
from .trajectory_models import ForecastWindow


METHODS = ("B03", "B05")
LANES = ("primary", "replay")


def paths(payload, method):
    runs = payload / "runs/S02"
    baseline = runs / "a1-binary-v1"
    fit = runs / f"a1-binary-{method}-h100-v1"
    return baseline, fit, fit.with_name(fit.name + "-replay")


def freeze(root, method, original, baseline, fitted, replay):
    hashes = {lane: {} for lane in LANES}
    for name in ("run-spec.json", "runtime-lock.json", "summary.json"):
        if (fitted / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"S02 A4 requires the independently replayed A1 {method}")
    for fold in original["splits"]:
        name = f"{method}.fold-{fold}"
        for lane, fitted_run in zip(LANES, (fitted, replay), strict=True):
            hashes[lane][fold] = source.digest(fitted_run / f"{name}.pt")
        if ((fitted / f"{name}.metrics.json").read_bytes() != (replay / f"{name}.metrics.json").read_bytes() or
                not equal_checkpoint(fitted / f"{name}.pt", replay / f"{name}.pt")):
            raise ValueError(f"S02 A1 paired evidence differs in {method} fold {fold}")
    input_hash = source.digest(baseline / "run-spec.json")
    if read_document(fitted / "run-spec.json")["baseline_protocol_sha256"] != input_hash:
        raise ValueError("S02 A4 checkpoint was fit to another A1 protocol")
    base = Path(__file__)
    files = (base, *(base.with_name(name) for name in ("s02_a4_adapter.py", "s02_benchmark.py", "trajectory_models.py")))
    write_json(root / "run-spec.json", {
        "source": "S02", "task": "A4", "variant": VARIANT, "version": source.VERSION, "conversion": CONVERSION,
        "methods": [method], "archive_sha256": original["archive_sha256"], "splits": original["splits"],
        "baseline_protocol_sha256": input_hash, "a1_fit_spec_sha256": source.digest(fitted / "run-spec.json"),
        "checkpoint_sha256": hashes, "source_code_sha256": {p.name: source.digest(p) for p in files},
        "reveal_minutes": REVEAL_MINUTES, "history_frames": source.HISTORY, "forecast_frames": source.HORIZON,
        "fit": "Same frozen A1 weights in both observation views. Primary and replay use their respective A1 weights.",
        "visibility": "Reveal the last five reporter frames at the scoring origin. Both views see the same known schedule.",
        "metric": "Frozen nMAE minus updated nMAE, weighted equally by cell, field, and replicate.",
    }, freeze=True)


def frozen_view(updated):
    visible = updated.observed.clone()
    visible[:, -REVEAL_MINUTES:] = False
    return ForecastWindow(torch.where(visible, updated.observations, 0), visible, updated.actions, updated.times)


def carry(window, horizon):
    known = window.observed
    frames = torch.arange(window.history_length, device=known.device)[None, :, None]
    latest = torch.where(known, frames, -1).max(dim=1, keepdim=True).values
    last = window.observations.gather(1, latest.clamp_min(0))
    return torch.where(latest >= 0, last, 0).expand(-1, horizon, -1)


def field_nmae(errors, valid):
    points = valid.sum(dim=-1)
    windows = points > 0
    per_window = errors.sum(dim=-1) / points.clamp_min(1)
    counts = windows.sum(dim=0)
    per_cell = (per_window * windows).sum(dim=0) / counts.clamp_min(1)
    if not (counts > 0).any():
        raise ValueError("S02 A4 field has no scored cells")
    return float(per_cell[counts > 0].mean())


@torch.inference_mode()
def score_field(field, model, center, scale, device):
    window, values = source.field_windows(field, center, scale)
    truth = torch.as_tensor(values, device=device)
    labels = truth.reshape(-1, source.HORIZON, 1)
    errors = {(name, view): [] for name in ("model", "persistence") for view in ("frozen", "updated")}
    revealed = 0
    for offset in range(0, len(labels), BATCH_SIZE):
        part = slice(offset, offset + BATCH_SIZE)
        updated = ForecastWindow(window.observations[part].to(device), window.observed[part].to(device),
                                 window.actions[part].to(device), window.times.to(device))
        targets = labels[part]
        available = targets.isfinite()
        revealed += int((available.any(dim=1) & updated.observed[:, -REVEAL_MINUTES:].any(dim=1)).sum())
        for name, view in (("frozen", frozen_view(updated)), ("updated", updated)):
            for key, point in (("model", model(view)["point"]), ("persistence", carry(view, source.HORIZON))):
                if point.shape != targets.shape or not point.isfinite().all():
                    raise ValueError(f"Invalid S02 A4 {key} {name} forecast on {field.file_id}")
                errors[key, name].append(torch.where(available, (point - targets).abs(), 0).double())
    valid = truth.isfinite()
    scores = {key: field_nmae(torch.cat(batches).reshape_as(truth), valid) for key, batches in errors.items()}
    return {"scores": {label: paired(scores[label, "frozen"], scores[label, "updated"])
                       for label in ("model", "persistence")},
            "scored_timepoints": int(valid.sum()), "scored_windows": int(valid.any(dim=-1).sum()),
            "observed_update_windows": revealed, "valid_cells": int(valid.any(dim=(0, 2)).sum())}


def paired(frozen, updated):
    return {"frozen": frozen, "updated": updated, "update_gain": error_gain(frozen, updated)}


def score_fold(baseline, fitted, original, fields, method, fold, device, registry):
    split = original["splits"][fold]
    center, scale = source.fit_scale([field for field in fields if split[field.file_id] == "train"])
    checkpoint = fitted / f"{method}.fold-{fold}.pt"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (weights["method"], weights["fold"], weights["feature_center"], weights["feature_scale"]) != (
            method, int(fold), center, scale):
        raise ValueError(f"S02 A4 {method} checkpoint scale differs for fold {fold}")
    model = registry.initialize_trajectory(method, observations=1, actions=1, outputs=1).to(device).eval()
    model.load_state_dict(weights["state_dict"])
    reference = read_document(baseline / f"fold-{fold}.metrics.json")["field_scores"]
    a1 = read_document(fitted / f"{method}.fold-{fold}.metrics.json")["field_scores"]
    out = {}
    for field in (field for field in fields if split[field.file_id] == "test"):
        result = score_field(field, model, center, scale, device)
        group = field.file_id
        for label, expected in (("model", a1[group]), ("persistence", reference[group]["persistence"])):
            if (not isclose(result["scores"][label]["updated"], expected["nmae"], rel_tol=1e-6, abs_tol=1e-8) or
                    any(result[k] != expected[k] for k in ("scored_windows", "scored_timepoints", "valid_cells"))):
                raise ValueError(f"S02 A4 revealed view differs from A1 for {method} on {group}")
        out[group] = result
    scores = {key: paired(*(mean(row["scores"][key][view] for row in out.values()) for view in ("frozen", "updated")))
              for key in ("model", "persistence")}
    return {"fold_update_gain": {method: scores["model"]["update_gain"]}, "fold": int(fold),
            "scores": scores, "fields": out, "scored_windows": sum(row["scored_windows"] for row in out.values()),
            "observed_update_windows": sum(row["observed_update_windows"] for row in out.values())}


def run(payload, batch, lane):
    baseline, _, _ = paths(payload, METHODS[0])
    acquisition = payload / "data/manifests/S02.json"
    print(f"S02 A4 {lane}: checking the frozen recordings and replicate splits", flush=True)
    original, fields = s02_models.load_frozen(baseline, acquisition, 4)
    registry = Registry.load()
    for method in METHODS:
        baseline, fitted, replay = paths(payload, method)
        root = batch / method
        output = root / lane
        output.mkdir(parents=True, exist_ok=True)
        freeze(root, method, original, baseline, fitted, replay)
        device, lock = runtime_lock(method, "cuda")
        lock["packages"]["pandas"] = metadata.version("pandas")
        if lock != read_document(fitted / "runtime-lock.json"):
            raise ValueError(f"S02 A4 must use the verified {method} H100 runtime")
        write_json(output / "runtime-lock.json", lock, freeze=True)
        origin = fitted if lane == "primary" else replay
        folds = {}
        for fold in original["splits"]:
            metrics = output / f"fold-{fold}.metrics.json"
            if not metrics.is_file():
                score = score_fold(baseline, origin, original, fields, method, fold, device, registry)
                write_json(metrics, score, freeze=True)
            folds[fold] = read_document(metrics)["fold_update_gain"]
            print(f"S02 A4 {method} {lane} fold {fold} H100 gain {folds[fold][method]:.8f}", flush=True)
        write_json(output / "summary.json", {"source": "S02", "task": "A4", "variant": VARIANT,
                                             "methods": [method], "folds": folds}, freeze=True)


def verified_method(root, method):
    spec_path = root / "run-spec.json"
    spec = read_document(spec_path)
    first, replay = root / "primary", root / "replay"
    folds = list(spec["splits"])
    for name in ("runtime-lock.json", "summary.json", *(f"fold-{fold}.metrics.json" for fold in folds)):
        if (first / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"S02 A4 {method} independent replay differs in {name}")
    lock = read_document(first / "runtime-lock.json")
    summary = read_document(first / "summary.json")
    if (lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"] or
            (spec["source"], spec["task"], spec["variant"], spec["methods"]) != ("S02", "A4", VARIANT, [method]) or
            (summary["source"], summary["task"], summary["variant"], summary["methods"]) != ("S02", "A4", VARIANT, [method]) or
            set(summary["folds"]) != set(folds) or set(folds) != {"1", "2", "3", "4", "5"}):
        raise ValueError(f"S02 A4 {method} requires all frozen H100 folds")
    metrics = {fold: read_document(first / f"fold-{fold}.metrics.json") for fold in folds}
    if any(row["fold_update_gain"] != summary["folds"][fold] or row["observed_update_windows"] <= 0
           for fold, row in metrics.items()):
        raise ValueError(f"S02 A4 {method} scores or reveal counts disagree")
    return spec, metrics


def verify(batch):
    proof = {}
    for method in METHODS:
        spec, metrics = verified_method(batch / method, method)
        proof[method] = {"run_spec_sha256": source.digest(batch / method / "run-spec.json"),
                         "folds": {fold: {"scores": row["scores"], "scored_windows": row["scored_windows"],
                                           "observed_update_windows": row["observed_update_windows"]}
                                   for fold, row in metrics.items()}}
    refs = [row["scores"]["persistence"] for row in proof[METHODS[0]]["folds"].values()]
    if any([row["scores"]["persistence"] for row in proof[method]["folds"].values()] != refs for method in METHODS):
        raise ValueError("S02 A4 methods used different persistence inputs or targets")
    series = {method: [row["scores"]["model"] for row in proof[method]["folds"].values()] for method in METHODS}
    report = {}
    for label, rows in {**series, "persistence": refs}.items():
        gains = [row["update_gain"] for row in rows]
        report[label] = {key: mean(row[key] for row in rows) for key in ("frozen", "updated", "update_gain")}
        report[label].update(fold_sample_sd=stdev(gains), folds_improved=sum(value > 0 for value in gains))
    result = {"source": "S02", "task": "A4", "variant": VARIANT, "status": "h100_observation_update_replays_verified",
              "baseline_protocol_sha256": spec["baseline_protocol_sha256"], "reveal_minutes": REVEAL_MINUTES,
              "methods": proof, "fold_macro": report}
    write_json(batch / "verification.json", result, freeze=True)
    print("Verified both S02 A4 models and matched persistence on five independent H100 folds", flush=True)
    return result


def fold_descriptor(payload, baseline, fold):
    return {"task": "A4", "fold": int(fold), "acquisition_manifest": str(payload / "data/manifests/S02.json"),
            "run_spec": str(baseline / "run-spec.json")}


def check_interface(pointer):
    dataset = adapter()
    card = dataset.task_card(pointer, "A4", VARIANT)
    if card.primary_metric != "update_gain" or dataset.data_card(pointer).allowed_tasks != ("A4",):
        raise ValueError("S02 A4 descriptor lacks the observation update task")
    for partition in ("train", "test"):
        frozen, updated, truth = next(dataset.paired_examples(pointer, partition))
        if (updated.origin != frozen.origin or updated.targets_at != frozen.targets_at or
                updated.targets_at != truth.targets_at or updated.actions != frozen.actions or
                len(updated.observations) - len(frozen.observations) != REVEAL_MINUTES or
                any(obs.available_at > frozen.origin - REVEAL_MINUTES for obs in frozen.observations)):
            raise ValueError("S02 A4 interface changes more than the revealed observations")


def publish(payload, batch):
    result = verify(batch)
    output = payload / "runs/S02"
    checked_interfaces = set()
    for method in METHODS:
        baseline, fitted, replay = paths(payload, method)
        root = batch / method
        spec = read_document(root / "run-spec.json")
        if source.digest(baseline / "run-spec.json") != spec["baseline_protocol_sha256"]:
            raise ValueError("S02 A4 scoring source changed before publication")
        name = f"a4-observation-update-{method}-h100-v1"
        for lane, fitted_run, tag in zip(LANES, (fitted, replay), ("", "-replay"), strict=True):
            with TemporaryDirectory(prefix=".s02-a4-formal-", dir=batch) as tmp:
                staged = Path(tmp) / name
                staged.mkdir()
                copyfile(root / "run-spec.json", staged / "run-spec.json")
                for filename in ("summary.json", "runtime-lock.json"):
                    copyfile(root / lane / filename, staged / filename)
                for fold in spec["splits"]:
                    pointer = staged / f"fold-{fold}.json"
                    write_json(pointer, fold_descriptor(payload, baseline, fold))
                    if fold not in checked_interfaces:
                        check_interface(pointer)
                        checked_interfaces.add(fold)
                    checkpoint = f"{method}.fold-{fold}.pt"
                    if source.digest(fitted_run / checkpoint) != spec["checkpoint_sha256"][lane][fold]:
                        raise ValueError(f"S02 A4 {method} checkpoint changed for {lane} fold {fold}")
                    copyfile(fitted_run / checkpoint, staged / checkpoint)
                    copyfile(root / lane / f"fold-{fold}.metrics.json", staged / f"fold-{fold}.metrics.json")
                target = output / f"{name}{tag}"
                if not target.exists():
                    staged.rename(target)
                elif ({p.name for p in staged.iterdir()} != {p.name for p in target.iterdir()} or
                      any(source.digest(p) != source.digest(target / p.name) for p in staged.iterdir())):
                    raise ValueError(f"Saved S02 A4 formal results differ at {target}")
    write_json(output / "a4-acceptance.json", result, freeze=True)
    print("Indexed S02 B03 and B05 under the formal A4 protocol", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--phase", choices=(*LANES, "verify", "publish"), required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    batch = payload / "pilot-runs/S02/a4-observation-update-v1"
    batch.mkdir(parents=True, exist_ok=True)
    with (batch / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            verify(batch)
        elif args.phase == "publish":
            publish(payload, batch)
        else:
            run(payload, batch, args.phase)


if __name__ == "__main__":
    main()
