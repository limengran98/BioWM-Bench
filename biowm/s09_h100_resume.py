"""Resume S09 B07 training and persist each completed fit before scoring."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import EPOCHS, SEED, STEP_SIZE, write_json
from .evidence import read_document
from .prefix_models import BATCH_SIZE, runtime_lock, train_data
from .registry import Registry
from .s02_benchmark import digest
from .s09_b07_checkpoint import fit_b07, save_checkpoint
from .s09_benchmark import S09
from .s09_h100 import ADDITIONAL_MODELS, METHODS, REMAINING_MODELS, fit_arx, fit_iterative, score


def run(manifest, baseline, output, training_methods=METHODS[:2]):
    device, lock = runtime_lock(training_methods[-1], "cuda")
    methods = (*training_methods, "persistence")
    receipt = read_document(baseline.parent / "B01.candidate-verification.json")
    spec = read_document(baseline / "run-spec.json")
    if (receipt["source"], receipt["task"], receipt["status"], receipt["primary"]) != (
            "S09", "A1", "candidate_replay_verified", baseline.name) or output.parent != baseline.parent:
        raise ValueError("Use the independently verified S09 pilot and a sibling output directory")
    adapter = S09()
    files, groups, _ = adapter.load(manifest)
    hashes = {file.local_path.name: file.sha256 for file in files}
    splits = adapter.assignments(groups)
    if (hashes, splits) != (spec["file_sha256"], spec["splits"]):
        raise ValueError("S09 H100 uses the verified data and replicate assignments")
    registry = Registry.load()
    objectives = {method: "closed-form ridge on H100" if method == "B01" else "masked forecast MSE on H100"
                  for method in training_methods}
    if len(training_methods) == 1:
        method = training_methods[0]
        method_spec = registry.method_runtimes["methods"][method]
        spec = {**spec, "method_settings": method_spec["settings"], "method_revision": method_spec["revision"],
                "numpy_seed_policy": "same fixed seed as PyTorch, plus fold"}
    write_json(output / "run-spec.json", {**spec, "methods": methods, "baseline_sha256": digest(baseline / "run-spec.json"),
               "training": {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": STEP_SIZE,
                            **objectives}}, freeze=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    if "B07" in training_methods:
        recipe = {"run_spec": digest(output / "run-spec.json"), "runtime": digest(output / "runtime-lock.json"),
                  "lane": output.name}
        for filename in ("bergen_benchmark.py", "prefix_models.py", "s09_b07_checkpoint.py", "trajectory_models.py"):
            recipe[filename] = digest(Path(__file__).with_name(filename))
    folds = {}
    for fold, split in splits.items():
        filename = output / f"fold-{fold}.metrics.json"
        weights = output / f"fold-{fold}.pt"
        training = output / f".fold-{fold}.B07.training.pt"
        if filename.is_file() and weights.is_file():
            training.unlink(missing_ok=True)
            folds[fold] = read_document(filename)
            continue
        reference = read_document(baseline / f"fold-{fold}.metrics.json")
        if reference["fold_nmae"] != receipt["folds"][fold]:
            raise ValueError(f"S09 CPU reference verification differs in fold {fold}")
        center, scale = map(np.asarray, (reference["train_center"], reference["train_scale"]))
        test = next(group for group in groups if split[group.id] == "test")
        seed = SEED + int(fold)
        torch.manual_seed(seed)
        np.random.seed(seed)
        models = [registry.initialize_trajectory(method, observations=1, actions=0, outputs=1).to(device)
                  for method in training_methods]
        if weights.is_file():
            checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            if set(checkpoint) != set(training_methods):
                raise ValueError(f"S09 fitted methods differ in fold {fold}")
            for method, model in zip(training_methods, models, strict=True):
                model.load_state_dict(checkpoint[method])
            print(f"S09 fold {fold} resuming held-out scoring from fitted weights", flush=True)
        else:
            train = [group for group in groups if split[group.id] == "train"]
            window, labels = train_data(train, center, scale, adapter.frame_minutes, device)
            for method, model in zip(training_methods, models, strict=True):
                print(f"S09 {method} H100 fold {fold} fitting {len(labels):,} windows on {lock['cuda']['device_name']}",
                      flush=True)
                if method == "B01":
                    fit_arx(model, window, labels)
                elif method == "B07":
                    fit_b07(model, window, labels, fold, seed, training, recipe)
                else:
                    fit_iterative(model, window, labels, method, fold, seed)
            checkpoint = {method: {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
                          for method, model in zip(training_methods, models, strict=True)}
            save_checkpoint(weights, checkpoint)
            print(f"S09 fold {fold} fitted weights saved before held-out scoring", flush=True)
        training.unlink(missing_ok=True)
        for model in models:
            model.eval()
        result = score(test, models, center, scale, adapter.frame_minutes, device, methods=methods)
        verified = reference["acquisition_scores"][test.id]
        if any(result[name] != verified[name] for name in ("scored_windows", "scored_cells", "windows_without_truth")):
            raise ValueError(f"S09 H100 score cohort differs in fold {fold}")
        folds[fold] = result
        write_json(filename, result)
        print(f"S09 H100 fold {fold}, nMAE {result['normalized_mae']}", flush=True)
    write_json(output / "summary.json", {"source": "S09", "task": "A1", "folds": folds,
               "macro_nmae": {method: mean(row["normalized_mae"][method] for row in folds.values()) for method in methods}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument("--additional-models", action="store_true", help="fit B04 and B05 instead of B01 and B03")
    selection_group.add_argument("--method", choices=REMAINING_MODELS, help="fit one of the remaining A1 methods")
    args = parser.parse_args()
    output, baseline = args.output.resolve(), args.baseline.resolve()
    if output in {baseline, baseline.with_name(baseline.name + "-replay")}:
        parser.error("Use a separate H100 candidate output directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection = ADDITIONAL_MODELS if args.additional_models else METHODS[:2]
        if args.method:
            selection = (args.method,)
        run(args.manifest.resolve(), baseline, output, selection)


if __name__ == "__main__":
    main()
