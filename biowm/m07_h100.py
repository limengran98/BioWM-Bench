"""Run the fixed M07 acquisition-day forecasts and their checkpoints on H100."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from .bergen_benchmark import ARCHITECTURES, EPOCHS, RIDGE, SEED, STEP_SIZE, write_json
from .evidence import read_document
from .m07_benchmark import M07
from .prefix_forecast import HISTORY, HORIZON, normalization
from .prefix_models import BATCH_SIZE, runtime_lock, train_data
from .registry import Registry
from .s02_benchmark import digest
from .s09_h100 import fit_arx, fit_iterative, score


def run(manifest, output, method, baseline):
    device, runtime = runtime_lock(method, "cuda")
    adapter = M07()
    files, groups, audit = adapter.load(manifest)
    splits = adapter.assignments(groups)
    registry = Registry.load()
    binding = registry.method_runtimes["methods"][method]
    protocol = {"source": adapter.source, "task": "A1", "variant": adapter.variant, "track": "controlled",
                "version": adapter.version, "conversion": adapter.conversion, "license": adapter.license,
                "file_sha256": {file.local_path.name: file.sha256 for file in files},
                "features": list(adapter.features), "frame_minutes": adapter.frame_minutes,
                "history_frames": HISTORY, "horizon_frames": HORIZON, "stride_frames": HORIZON,
                "visible_action_channels": [], "visible_context_keys": [], "metrics": ["normalized_mae"],
                "measurements": [group.spec() for group in groups], "audit": audit, "splits": splits}
    methods = (method, "persistence") if method == "B01" else (method,)
    settings = {"methods": methods, "method_revision": binding["revision"], "method_settings": binding["settings"],
                "seed": SEED, "source_code_sha256": {name: digest(Path(__file__).with_name(name)) for name in (
                    "m07_h100.py", "m07_benchmark.py", "grouped_prefix.py", "prefix_forecast.py",
                    "prefix_models.py", "bergen_benchmark.py", "trajectory_models.py", "s09_h100.py")}}
    if method == "B01":
        settings["training"] = {"objective": "ridge on normalized next frame", "ridge": RIDGE}
    else:
        original = read_document(baseline)
        if any(original[key] != value for key, value in protocol.items() if key != "audit"):
            raise ValueError("M07 baseline differs from the frozen source or scoring protocol")
        if original["methods"] != ["B01", "persistence"]:
            raise ValueError("M07 requires the paired B01 and persistence protocol")
        settings["baseline_protocol_sha256"] = digest(baseline)
        settings["training"] = {"objective": "masked forecast MSE", "batch_size": BATCH_SIZE,
                                "epochs": EPOCHS, "learning_rate": STEP_SIZE}
    write_json(output / "run-spec.json", {**protocol, **settings}, freeze=True)
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    folds = {}
    for fold, assigned in splits.items():
        write_json(output / f"fold-{fold}.json", {"fold": int(fold), "acquisition_manifest": str(manifest)}, freeze=True)
        metric = output / f"fold-{fold}.metrics.json"
        checkpoint = output / f"{method}.fold-{fold}.pt"
        if metric.is_file() and checkpoint.is_file():
            folds[fold] = read_document(metric)["fold_nmae"]
            continue
        train = [group for group in groups if assigned[group.id] == "train"]
        test = next(group for group in groups if assigned[group.id] == "test")
        center, scale = normalization(train)
        window, labels = train_data(train, center, scale, adapter.frame_minutes, device)
        seed = SEED + int(fold)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = registry.initialize_trajectory(method, observations=1, actions=0, outputs=1).to(device)
        print(f"M07 {method} fold {fold}/{adapter.folds} fitting {len(labels):,} windows on {runtime['cuda']['device_name']}",
              flush=True)
        if method == "B01":
            fit_arx(model, window, labels)
        else:
            fit_iterative(model, window, labels, method, fold, seed, source=adapter.source)
        evaluated = score(test, (model.eval(),), center, scale, adapter.frame_minutes, device,
                          methods=(method, "persistence"))
        if (evaluated["scored_windows"], evaluated["scored_cells"], evaluated["windows_without_truth"]) != (
                test.spec()["prediction_windows"], len(test.cell_ids), 0):
            raise ValueError(f"M07 fold {fold} scored an unexpected cohort")
        folds[fold] = {key: evaluated["normalized_mae"][key] for key in methods}
        pending = checkpoint.with_suffix(".pt.tmp")
        torch.save({"method": method, "fold": int(fold), "state_dict": model.cpu().state_dict(),
                    "feature_center": center.tolist(), "feature_scale": scale.tolist()}, pending)
        pending.replace(checkpoint)
        write_json(metric, {"fold": int(fold), "fold_nmae": folds[fold], "acquisition_scores": {test.id: evaluated},
                            "scored_cells": evaluated["scored_cells"], "scored_windows": evaluated["scored_windows"],
                            "train_center": center.tolist(), "train_scale": scale.tolist()})
        print(f"M07 {method} fold {fold} completed, nMAE {folds[fold]}", flush=True)
    write_json(output / "summary.json", {"source": adapter.source, "task": "A1", "variant": adapter.variant,
                                         "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=ARCHITECTURES, required=True)
    parser.add_argument("--baseline", type=Path)
    options = parser.parse_args()
    if (options.method != "B01") != (options.baseline is not None):
        parser.error("B02–B08 require the M07 B01 run-spec.json as --baseline")
    output = options.output.resolve()
    if options.baseline and output == options.baseline.resolve().parent:
        parser.error("Choose a separate output directory for each method")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options.manifest.resolve(), output, options.method, options.baseline)


if __name__ == "__main__":
    main()
