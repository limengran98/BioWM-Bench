"""Replay action-conditioned methods on the frozen S02 binary A1 protocol."""

import argparse
import fcntl
from importlib import metadata
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from . import s02_benchmark as source
from .bergen_benchmark import ARCHITECTURES, EPOCHS, SEED, STEP_SIZE, train_windows, write_json
from .evidence import read_document
from .interfaces import SplitMember, validate_splits
from .prefix_models import BATCH_SIZE, predict, runtime_lock
from .registry import Registry
from .trajectory_models import ForecastWindow


def load_frozen(baseline, manifest, workers):
    frozen = read_document(baseline / "run-spec.json")
    fields, entry = source.load_acquired(manifest, workers)
    identity = (frozen["source"], frozen["version"], frozen["task"], frozen["variant"], frozen["archive_sha256"])
    if identity != ("S02", source.VERSION, "A1", source.VARIANT, entry["sha256"]):
        raise ValueError("Use the verified S02 binary A1 baseline")
    dimensions = ("history_frames", "horizon_minutes", "forecast_stride_minutes")
    if (tuple(frozen[name] for name in dimensions) != (source.HISTORY, source.HORIZON, source.HORIZON)
            or frozen["action"] != "recorded 0/1 preset light schedule, including known future slots"):
        raise ValueError("The frozen S02 window and action policy differ")
    if frozen["files"] != [source.recording_spec(field) for field in fields]:
        raise ValueError("The measured fields or binary pulse schedules differ from the frozen baseline")
    folds = {}
    for fold in sorted({field.replicate for field in fields}):
        members = [SplitMember(field.file_id, "test" if field.replicate == fold else "train",
                               {"replicate": str(field.replicate), "field": field.file_id}) for field in fields]
        validate_splits(members, ("replicate", "field"))
        folds[str(fold)] = {member.id: member.partition for member in members}
    if folds != frozen["splits"] or set(folds) != {"1", "2", "3", "4", "5"}:
        raise ValueError("The five published S02 replicate holdouts differ")
    return frozen, fields


def train_data(fields, center, scale, device):
    histories, actions, labels = [], [], []
    for field in fields:
        window, truth = source.field_windows(field, center, scale)
        histories.append(window.observations)
        actions.append(window.actions)
        labels.append(torch.from_numpy(truth.reshape(-1, source.HORIZON, 1)))
    observations = torch.cat(histories).to(device)
    packed = ForecastWindow(observations, observations.isfinite(), torch.cat(actions).to(device),
                            window.times.to(device))
    packed.validate(fixed_step=True)
    return packed, torch.cat(labels).to(device)


def score_field(field, model, center, scale, device):
    window, targets = source.field_windows(field, center, scale)
    with torch.inference_mode():
        point = predict(model, window, device)["point"].numpy().reshape(targets.shape)
    if not np.isfinite(point).all():
        raise ValueError(f"Nonfinite forecast in {field.member}")
    return source.summarize_errors(point - targets)


def run(baseline, manifest, output, method, workers):
    frozen, fields = load_frozen(baseline, manifest, workers)
    registry = Registry.load()
    dataset = registry.by_source["S02"]
    if (dataset["adapter"]["tasks"]["A1"]["status"] != "ready"
            or registry.compatibility(dataset, registry.by_method[method], "A1") not in {"native", "adapted"}):
        raise ValueError(f"S02 A1 is not ready for {method}")
    device, lock = runtime_lock(method, "cuda")
    lock["packages"]["pandas"] = metadata.version("pandas")
    files = ("s02_models.py", "s02_benchmark.py", "prefix_models.py", "bergen_benchmark.py", "trajectory_models.py")
    hashes = {name: source.digest(Path(__file__).with_name(name)) for name in files}
    native = registry.method_runtimes["methods"][method]
    write_json(output / "run-spec.json", {**frozen, "methods": [method], "method_revision": native["revision"],
               "settings": native["settings"], "baseline_protocol_sha256": source.digest(baseline / "run-spec.json"),
               "source_code_sha256": hashes,
               "training": {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                            "learning_rate": STEP_SIZE, "gradient_clip_norm": 5.0,
                            "optimizer": "Adam", "objective": "masked forecast mean squared error"}}, freeze=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    folds = {}
    for label, split in frozen["splits"].items():
        fold = int(label)
        train = [field for field in fields if split[field.file_id] == "train"]
        test = [field for field in fields if split[field.file_id] == "test"]
        center, scale = source.fit_scale(train)
        window, labels = train_data(train, center, scale, device)
        seed = SEED + fold
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = registry.initialize_trajectory(method, observations=1, actions=1, outputs=1).to(device)
        print(f"S02 {method} fold {fold} fitting {len(labels):,} windows on cuda", flush=True)
        train_windows(model, window, labels, seed=seed, batch_size=BATCH_SIZE)
        scores = {field.file_id: score_field(field, model.eval(), center, scale, device) for field in test}
        folds[label] = {method: mean(row["nmae"] for row in scores.values())}
        write_json(output / f"{method}.fold-{fold}.metrics.json", {"fold": fold, "field_scores": scores,
                   "within_replicate_macro_nmae": folds[label], "train_center": center, "train_scale": scale,
                   "train_fields": len(train), "test_fields": len(test),
                   "repeated_programs_across_split": sorted({field.program for field in train}
                                                             & {field.program for field in test})})
        checkpoint = output / f"{method}.fold-{fold}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": model.cpu().state_dict(), "method": method, "fold": fold,
                    "feature_center": center, "feature_scale": scale}, temporary)
        temporary.replace(checkpoint)
        print(f"S02 {method} fold {fold} nMAE {folds[label][method]:.6f}", flush=True)
    write_json(output / "summary.json", {"source": "S02", "task": "A1", "variant": source.VARIANT, "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=ARCHITECTURES[1:], required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    output = args.output.resolve()
    baseline = args.baseline.resolve()
    if output in (baseline, baseline.with_name(baseline.name + "-replay")):
        parser.error("choose a new output directory for the method")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(baseline, args.manifest.resolve(), output, args.method, args.workers)


if __name__ == "__main__":
    main()
