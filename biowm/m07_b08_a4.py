"""Re-score a completed M07 B08 fold with matched draws for both origin views."""

import argparse
from collections import Counter
import fcntl
from math import isclose, isfinite
from pathlib import Path
from time import sleep

import numpy as np
import torch

from .bergen_benchmark import EPOCHS, SEED, write_json
from .evidence import read_document
from .m07_a4 import CONVERSION, FOLDS, LANES, VARIANT, a1_run, frozen_persistence, frozen_predictor, weight_name
from .m07_a4_followup import TOLERANCE
from .m07_benchmark import M07
from .prefix_forecast import HISTORY, HORIZON, normalization
from .prefix_models import BATCH_SIZE, runtime_lock
from .registry import Registry
from .s02_benchmark import digest
from .s09_h100 import score


METHOD = "B08"
SCORES = ("B08.frozen", "B08.updated", "persistence.frozen", "persistence.updated")


def advance_training_rng(model, device, windows, batch_size, epochs):
    """Replay the draw counts of the pinned B08 fit, with no gradient updates."""
    full_batches, tail = divmod(windows, batch_size)
    batches = Counter({batch_size: full_batches})
    if tail:
        batches[tail] += 1
    cuda_generator = torch.cuda.default_generators[device.index]
    start = cuda_generator.get_offset()
    consumed = 0
    for size, count in batches.items():
        if count == 0:
            continue
        before = cuda_generator.get_offset()
        torch.randn((size, model.samples, model.recognition.hidden_size), device=device, dtype=torch.float32)
        consumed += (cuda_generator.get_offset() - before) * count * epochs
    cuda_generator.set_offset(start + consumed)
    # Each of the fixed Euler forecast segments draws one Brownian seed from legacy NumPy RNG.
    np.random.randint(0, 2 ** 31 - 1, size=sum(batches.values()) * epochs * HORIZON)


def paired_predictor(model, device):
    frozen = frozen_predictor(model)

    def predict(window):
        state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[device.index]):
                return frozen(window)
        finally:
            np.random.set_state(state)

    return predict


def staged_inputs(payload, run, fold):
    manifest = payload / "data/manifests/M07.json"
    reference = payload / "runs/M07/a4-origin-frame-h100-v1/run-spec.json"
    proof_path = reference.parent.parent / "a4-acceptance.json"
    proof = read_document(proof_path)
    a4 = read_document(reference)
    plan = read_document(run / "run-spec.json")
    frozen = ("baseline_protocol_sha256", "splits", "history_frames", "horizon_frames")
    if (proof["status"] != "h100_observation_update_replays_verified"
            or proof["run_spec_sha256"] != digest(reference)
            or (a4["source"], a4["task"], a4["variant"], a4["conversion"]) != ("M07", "A4", VARIANT, CONVERSION)
            or (plan["source"], plan["task"], plan["variant"], plan["methods"]) != ("M07", "A1", M07.variant, [METHOD])
            or any(plan[key] != a4[key] for key in frozen)
            or (plan["history_frames"], plan["horizon_frames"]) != (HISTORY, HORIZON)
            or plan["seed"] != SEED or plan["training"]["batch_size"] != BATCH_SIZE or plan["training"]["epochs"] != EPOCHS):
        raise ValueError("M07 B08 needs its pinned A1 fit and the accepted A4 reference")
    files, groups, _ = M07().load(manifest)
    if (M07().assignments(groups) != plan["splits"]
            or {file.local_path.name: file.sha256 for file in files} != plan["file_sha256"]
            or any(digest(Path(__file__).with_name(name)) != sha for name, sha in plan["source_code_sha256"].items())):
        raise ValueError("M07 B08 inputs or fitting code differ from the frozen A1 run")
    heldout, = (group for group in groups if plan["splits"][fold][group.id] == "test")
    train = [group for group in groups if plan["splits"][fold][group.id] == "train"]
    return plan, proof["folds"][fold], proof_path, train, heldout


def evaluate(payload, run, fold, lane):
    plan, reference, proof_path, train, heldout = staged_inputs(payload, run, fold)
    device, runtime = runtime_lock(METHOD, "cuda")
    if runtime != read_document(run / "runtime-lock.json"):
        raise ValueError("M07 B08 scoring requires its pinned CUDA runtime")
    checkpoint = run / weight_name(METHOD, fold)
    metrics = run / f"fold-{fold}.metrics.json"
    previous = read_document(metrics)
    center, scale = normalization(train)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (weights["method"], weights["fold"], weights["feature_center"], weights["feature_scale"]) != (
            METHOD, int(fold), center.tolist(), scale.tolist()):
        raise ValueError("M07 B08 checkpoint differs from the fold normalization")
    seed = SEED + int(fold)
    torch.manual_seed(seed)
    np.random.seed(seed)
    registry = Registry.load()
    binding = registry.method_runtimes["methods"][METHOD]
    if (binding["settings"], binding["revision"]) != (plan["method_settings"], plan["method_revision"]):
        raise ValueError("M07 B08 runtime settings differ from its fit")
    model = registry.initialize_trajectory(METHOD, observations=1, actions=0, outputs=1).to(device).eval()
    model.load_state_dict(weights["state_dict"])
    training_windows = sum(group.spec()["prediction_windows"] for group in train)
    advance_training_rng(model, device, training_windows, BATCH_SIZE, EPOCHS)
    scored = score(heldout, (paired_predictor(model, device), model, frozen_persistence), center, scale,
                   M07.frame_minutes, device, methods=SCORES)
    errors = scored.pop("normalized_mae")
    expected = {"B08.updated": previous["fold_nmae"][METHOD],
                **{f"persistence.{view}": reference["scores"]["persistence"][view] for view in ("frozen", "updated")}}
    if (heldout.id != reference["acquisition"] or scored["windows_without_truth"] != 0
            or any(scored[key] != reference[key] or scored[key] != previous[key]
                   for key in ("scored_cells", "scored_windows"))
            or any(not isfinite(value) for value in errors.values())
            or any(not isclose(errors[key], value, rel_tol=0, abs_tol=TOLERANCE) for key, value in expected.items())):
        raise ValueError(f"M07 B08 paired scoring differs from the A1 or matched reference scores: {errors}")
    return {"source": "M07", "task": "A4", "variant": VARIANT, "method": METHOD, "lane": lane,
            "fold": int(fold), "acquisition": heldout.id, **scored, "normalized_mae": errors,
            "status": "h100_matched_noise_fold_scored", "rng_seed": seed, "training_windows": training_windows,
            "rng_rule": "Recreate post-fit CUDA and NumPy state and use common draws across origin views.",
            "reference_absolute_differences": {key: abs(errors[key] - value) for key, value in expected.items()},
            "a1_metrics_sha256": digest(metrics), "a1_checkpoint_sha256": digest(checkpoint),
            "a1_protocol_sha256": digest(run / "run-spec.json"), "a4_reference_sha256": digest(proof_path),
            "scorer_sha256": digest(Path(__file__)), "runtime": runtime}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--fold", required=True, choices=FOLDS)
    parser.add_argument("--lane", default="primary", choices=LANES)
    parser.add_argument("--wait", action="store_true", help="Wait for the requested finished A1 fold")
    args = parser.parse_args()
    payload = args.payload.resolve()
    root = payload / "pilot-runs/M07/a4-b08-matched-noise-v1" / args.lane
    root.mkdir(parents=True, exist_ok=True)
    run = a1_run(payload, METHOD, args.lane)
    finished = (run / f"fold-{args.fold}.metrics.json", run / weight_name(METHOD, args.fold))
    with (root / f".fold-{args.fold}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not all(path.is_file() for path in finished):
            if not args.wait:
                parser.error("The selected A1 fold is still pending")
            sleep(15)
        result = evaluate(payload, run, args.fold, args.lane)
        write_json(root / f"fold-{args.fold}.json", result, freeze=True)
        print(f"M07 B08 A4 {args.lane} fold {args.fold}: {result['normalized_mae']}", flush=True)


if __name__ == "__main__":
    main()
