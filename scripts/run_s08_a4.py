"""Score the S08 origin-frame reveal on tracks observable before the origin."""

import argparse
from dataclasses import replace
import fcntl
from functools import partial
from importlib import metadata
from pathlib import Path
from statistics import mean
from time import sleep

import numpy as np
import torch

from biowm.bergen_benchmark import SEED, write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.grouped_prefix import Acquisition
from biowm.prefix_forecast import HISTORY, HORIZON, forecast_window
from biowm.prefix_models import BATCH_SIZE, load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import carry, paired
from biowm.s04_a4 import hide_origin


VARIANT = "nuclear_fluorescence_preorigin_reveal"
RUN = "a4-preorigin-reveal-h100-v1"
LANES = ("primary", "replay")
METHODS = tuple(f"B{number:02d}" for number in range(1, 9))
VERIFIED_PREVIOUS_SCORERS = {
    "fc2bf46b3e7d16eb6f8688751fe9c2fa45e38aa5973d22341a2b0cc9c8e49a8d",
    "624ca7f1886b396daabde627e891e46d6533aa52bb142d533acafb242859513d",
}


class PreoriginAcquisition(Acquisition):
    def eligible(self, start):
        return np.isfinite(self.values[:, start:start + HISTORY - 1]).any(axis=(1, 2))


def weights_for(baseline, original, method, *, stage_ready_folds=False):
    fit = baseline if method == "B01" else baseline.with_name(f"a1-nuclear-prefix-{method}-h100-v1")
    replay = fit.with_name(f"{fit.name}-replay")
    spec = read_document(fit / "run-spec.json")
    fields = ("source", "task", "variant", "splits", "file_sha256", "features", "history_frames",
              "horizon_frames", "stride_frames", "frame_minutes", "visible_action_channels", "visible_context_keys")
    if (any(spec[field] != original[field] for field in fields) or method not in spec["methods"]
            or (method != "B01" and spec.get("baseline_protocol_sha256") != digest(baseline / "run-spec.json"))):
        raise ValueError(f"{method} does not share the frozen S08 A1 inputs")
    replay_finished = (replay / "summary.json").is_file()
    names = ("run-spec.json", "runtime-lock.json")
    if replay_finished or not stage_ready_folds:
        names += ("summary.json",)
    for name in names:
        if read_document(fit / name) != read_document(replay / name):
            raise ValueError(f"S08 {method} A1 replay differs in {name}")
    prefix = "" if method == "B01" else f"{method}."
    weights, norms = {}, {}
    for fold in original["splits"]:
        descriptor = f"fold-{fold}.json"
        metric = f"{prefix}fold-{fold}.metrics.json"
        checkpoint = f"{method}.fold-{fold}.pt"
        if stage_ready_folds and not replay_finished and not all(
                (replay / name).is_file() for name in (descriptor, metric, checkpoint)):
            continue
        if any(read_document(folder / descriptor) != read_document(baseline / descriptor)
               for folder in (fit, replay)) or read_document(fit / metric) != read_document(replay / metric):
            raise ValueError(f"S08 {method} A1 replay differs on fold {fold}")
        if not equal_checkpoint(fit / checkpoint, replay / checkpoint):
            raise ValueError(f"S08 {method} A1 checkpoint differs on fold {fold}")
        weights[fold] = {lane: folder / checkpoint for lane, folder in zip(LANES, (fit, replay))}
        record = read_document(fit / metric)
        norms[fold] = record["train_center"], record["train_scale"]
    return read_document(fit / "runtime-lock.json"), weights, norms


@torch.inference_mode()
def score_group(group, model, center, scale, frame, device, seed, *, seed_brownian=False):
    error_sums = np.zeros((4, len(group.cell_ids)), dtype=np.float64)
    counts = np.zeros(len(group.cell_ids), dtype=np.int64)
    candidates = revealed = revealed_and_scored = 0
    for start in group.starts:
        cells = np.flatnonzero(group.eligible(start))
        candidates += len(cells)
        for offset in range(0, len(cells), BATCH_SIZE):
            batch = cells[offset:offset + BATCH_SIZE]
            values = group.values[batch, start:start + HISTORY + HORIZON]
            normalized = torch.as_tensor(((values - center) / scale).astype(np.float32), device=device)
            window = forecast_window(normalized, frame)
            truth = normalized[:, HISTORY:]
            mask = truth.isfinite()
            number = mask.sum(dim=(1, 2))
            update = window.observed[:, -1].any(dim=-1)
            revealed += int(update.sum())
            revealed_and_scored += int((update & (number > 0)).sum())
            counts[batch] += (number > 0).cpu().numpy()
            preds = []
            for view in (hide_origin(window), window):
                with torch.random.fork_rng(devices=[device.index]):
                    batch_seed = seed + start + offset
                    torch.manual_seed(batch_seed)
                    if seed_brownian:
                        # torchsde draws the Brownian entropy from NumPy, independently of Torch.
                        numpy_state = np.random.get_state()
                        try:
                            np.random.seed(batch_seed)
                            point = model(view)["point"]
                        finally:
                            np.random.set_state(numpy_state)
                    else:
                        point = model(view)["point"]
                    preds.extend((point, carry(view, HORIZON)))
            for i, prediction in enumerate(preds):
                if prediction.shape != truth.shape or not prediction.isfinite().all():
                    raise ValueError(f"Invalid S08 A4 prediction for {group.id} at frame {start}")
                error = torch.where(mask, (prediction - truth).abs(), 0).sum(dim=(1, 2)) / number.clamp_min(1)
                error_sums[i, batch] += error.cpu().numpy()
    present = counts > 0
    if not present.any() or not revealed_and_scored:
        raise ValueError(f"S08 A4 requires scored examples with a revealed frame for {group.id}")
    hidden, hidden_base, visible, visible_base = (error_sums[:, present] / counts[present]).mean(axis=1).tolist()
    return {"candidate_windows": candidates, "revealed_windows": revealed, "scored_windows": int(counts.sum()),
            "scored_cells": int(present.sum()), "observed_update_windows": revealed_and_scored,
            "model": paired(hidden, visible), "persistence": paired(hidden_base, visible_base)}


def verify_method(root, method, splits):
    folds = {}
    plan_digest = digest(root / "run-spec.json")
    for fold in splits:
        primary, replay = (read_document(root / lane / f"fold-{fold}.json") for lane in LANES)
        if primary != replay or primary["run_spec_sha256"] != plan_digest:
            raise ValueError(f"S08 A4 independent scoring differs for {method} fold {fold}")
        folds[fold] = primary
    write_json(root / "verification.json", {"source": "S08", "task": "A4", "variant": VARIANT,
               "method": method, "status": "h100_candidate_replays_verified", "folds": folds}, freeze=True)


def score_fold(registry, groups, frame, device, method, lane, fold, path, norm, plan_path, output):
    plan = read_document(plan_path)
    if output.is_file():
        if read_document(output)["run_spec_sha256"] != digest(plan_path):
            raise ValueError(f"Wrong scoring plan for S08 {method} {lane} fold {fold}")
        return
    if digest(path) != plan["checkpoint_sha256"][fold][lane]:
        raise ValueError(f"S08 A4 checkpoint changed for {method} {lane} fold {fold}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    center, scale = norm
    if (checkpoint["method"], checkpoint["fold"], checkpoint["feature_center"], checkpoint["feature_scale"]) != (
            method, int(fold), center, scale):
        raise ValueError(f"Wrong A1 checkpoint for S08 {method} fold {fold}")
    model = registry.initialize_trajectory(method, observations=1, actions=0, outputs=1).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    score = partial(score_group, model=model, center=np.asarray(center), scale=np.asarray(scale),
                    frame=frame, device=device, seed=SEED + int(fold), seed_brownian=method == "B08")
    rows = {}
    for group in groups:
        if plan["splits"][fold][group.id] == "test":
            print(f"S08 A4 {method} {lane} fold {fold} scoring {group.id}", flush=True)
            rows[group.id] = score(group)
    scores = {name: paired(*(mean(row[name][view] for row in rows.values())
                              for view in ("frozen", "updated"))) for name in ("model", "persistence")}
    write_json(output, {"fold": int(fold), "groups": rows, "scores": scores,
                        "run_spec_sha256": digest(plan_path)}, freeze=True)
    print(f"S08 A4 {method} {lane} fold {fold} scored on H100", flush=True)


def score_ready_b07(root, plan, lock, weights, norms, registry, groups, frame, device):
    stage = root / "ready-folds"
    stage.mkdir(exist_ok=True)
    for lane in LANES:
        (stage / lane).mkdir(exist_ok=True)
        write_json(stage / lane / "runtime-lock.json", lock, freeze=True)
    for fold, paths in weights.items():
        fold_plan = stage / f"fold-{fold}.run-spec.json"
        write_json(fold_plan, {**plan, "splits": {fold: plan["splits"][fold]},
                               "checkpoint_sha256": {fold: plan["checkpoint_sha256"][fold]}}, freeze=True)
        for lane, path in paths.items():
            score_fold(registry, groups, frame, device, "B07", lane, fold, path, norms[fold],
                       fold_plan, stage / lane / f"fold-{fold}.json")
        first, second = [(stage / lane / f"fold-{fold}.json").read_bytes() for lane in LANES]
        if first != second:
            raise ValueError(f"S08 A4 independent scoring differs for B07 fold {fold}")
    return stage


def run(payload, methods):
    registry = Registry.load()
    baseline = payload / "runs/S08/a1-nuclear-prefix-v1"
    original = read_document(baseline / "run-spec.json")
    pending = {method: weights_for(baseline, original, method, stage_ready_folds=method == "B07")
               for method in methods}
    if not any(weights for _, weights, _ in pending.values()):
        return methods
    device, _ = runtime_lock(methods[0], "cuda")
    print(f"S08 A4 loading frozen acquisition splits for {', '.join(methods)}", flush=True)
    frozen, groups, splits, frame = load_frozen(registry, baseline, payload / "data/manifests/S08.json")
    groups = [PreoriginAcquisition(group.id, group.cell_ids, group.first_minute, group.values) for group in groups]
    store = payload / "pilot-runs/S08" / RUN
    modules = Path(__file__).resolve().parents[1] / "biowm"
    files = (Path(__file__), modules / "s08_benchmark.py", modules / "prefix_forecast.py",
             modules / "trajectory_models.py", modules / "s04_a4.py", modules / "s02_observation_update.py")
    code = {file.name: digest(file) for file in files}
    unfinished = []
    for method, (expected, weights, norms) in pending.items():
        if not weights:
            unfinished.append(method)
            continue
        device, lock = runtime_lock(method, "cuda")
        lock["packages"].update({name: metadata.version(name)
                                 for name in expected["packages"].keys() - lock["packages"].keys()})
        if any(lock[key] != expected[key] for key in ("packages", "python", "torch_threads")) or (
                method != "B01" and lock != expected):
            raise ValueError(f"S08 A4 requires {method}'s frozen A1 package versions and H100 runtime")
        root = store / method
        root.mkdir(parents=True, exist_ok=True)
        plan = {"source": "S08", "task": "A4", "variant": VARIANT, "method": method, "splits": splits,
                "baseline_protocol_sha256": digest(baseline / "run-spec.json"), "frame_minutes": frame,
                "history_frames": frozen["history_frames"], "forecast_frames": frozen["horizon_frames"],
                "stride_frames": frozen["stride_frames"], "scoring_code_sha256": code,
                "window_eligibility": "At least one finite observation in the seven frames before the origin",
                "revealed_input": "Unmask the origin frame if observed. The same tracks and four future frames are used in both arms.",
                "checkpoint_sha256": {fold: {lane: digest(path) for lane, path in paths.items()}
                                       for fold, paths in weights.items()}}
        plan_path = root / "run-spec.json"
        if method == "B08":
            plan["rng_policy"] = "Same explicit NumPy Brownian entropy and Torch seed in both views: base seed + fold + window start + batch offset."
        if (root / "verification.json").is_file():
            published = read_document(plan_path)
            scorer = published["scoring_code_sha256"][Path(__file__).name]
            previous = {**plan, "scoring_code_sha256": {**code, Path(__file__).name: scorer}}
            if scorer in VERIFIED_PREVIOUS_SCORERS and published == previous:
                verify_method(root, method, splits)
                continue
            if published == plan:
                verify_method(root, method, splits)
                continue
        stage = None
        if method == "B07":
            stage = score_ready_b07(root, plan, lock, weights, norms, registry, groups, frame, device)
            if weights.keys() != splits.keys() or not (
                    baseline.with_name("a1-nuclear-prefix-B07-h100-v1-replay") / "summary.json").is_file():
                unfinished.append(method)
                continue
            _, fully_verified, _ = weights_for(baseline, original, method)
            if {fold: {lane: digest(path) for lane, path in paths.items()}
                for fold, paths in fully_verified.items()} != plan["checkpoint_sha256"]:
                raise ValueError("S08 A4 B07 weights changed after fold staging")
        write_json(plan_path, plan, freeze=True)
        for lane in LANES:
            folder = root / lane
            folder.mkdir(exist_ok=True)
            write_json(folder / "runtime-lock.json", lock, freeze=True)
            for fold in splits:
                output = folder / f"fold-{fold}.json"
                if stage is None:
                    score_fold(registry, groups, frame, device, method, lane, fold, weights[fold][lane],
                               norms[fold], plan_path, output)
                else:
                    result = read_document(stage / lane / output.name)
                    write_json(output, {**result, "run_spec_sha256": digest(plan_path)}, freeze=True)
        verify_method(root, method, splits)
    return unfinished


def replay_snapshot(payload):
    replay = payload / "runs/S08/a1-nuclear-prefix-B07-h100-v1-replay"
    return {p.name for p in replay.iterdir() if p.suffix in {".json", ".pt"} and not p.name.startswith(".")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--method", action="append", required=True, choices=METHODS)
    parser.add_argument("--wait", action="store_true", help="Wait for the outstanding B07 A1 fold")
    args = parser.parse_args()
    queue = args.payload / "pilot-runs/S08" / RUN
    queue.mkdir(parents=True, exist_ok=True)
    with (queue / ".lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("S08 A4 already has a scoring process") from None
        methods = list(dict.fromkeys(args.method))
        while methods:
            readiness = replay_snapshot(args.payload) if "B07" in methods else None
            methods = run(args.payload, methods)
            if not args.wait or not methods:
                return
            torch.cuda.empty_cache()
            print("S08 A4 B07 waiting for the next frozen A1 replay artifact", flush=True)
            while readiness == replay_snapshot(args.payload):
                sleep(30)


if __name__ == "__main__":
    main()
