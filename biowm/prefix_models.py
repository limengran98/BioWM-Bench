"""Train B02–B08 on an accepted, action-free A1 prefix protocol."""

import argparse
from functools import partial
import fcntl
from importlib import metadata
import os
from pathlib import Path
import platform
from statistics import mean

import numpy as np
import torch

from . import m01_benchmark
from .bergen_benchmark import ARCHITECTURES, EPOCHS, SEED, STEP_SIZE, train_windows, write_json
from .evidence import read_document
from .grouped_prefix import GroupedPrefix
from .prefix_forecast import HISTORY, HORIZON, METRICS, forecast_window, normalization, score
from .registry import Registry
from .s02_benchmark import digest
from .trajectory_models import ForecastWindow

BATCH_SIZE = 512
DEPENDENCIES = {"B06": ("torchdiffeq",), "B07": ("torchcde", "torchdiffeq"),
                "B08": ("torchsde", "trampoline")}


def load_frozen(registry, baseline, manifest):
    frozen = read_document(baseline / "run-spec.json")
    source = frozen["source"]
    if source == "S05":
        from . import s05_benchmark

        file, groups = s05_benchmark.load_source(manifest)
        files = (file,)
        splits = {str(fold): s05_benchmark.membership(groups, fold) for fold in s05_benchmark.FOLDS}
        frame = s05_benchmark.FRAME_MINUTES
        version, variant, conversion = s05_benchmark.VERSION, s05_benchmark.VARIANT, s05_benchmark.CONVERSION
        expected_hashes = {file.local_path.name: frozen["archive_sha256"]}
    elif source == "S01":
        from . import s01_benchmark

        files, groups = s01_benchmark.load_source(manifest)
        splits = {str(fold): s01_benchmark.membership(groups, fold) for fold in s01_benchmark.FOLDS}
        frame = s01_benchmark.FRAME_MINUTES
        version, variant, conversion = s01_benchmark.VERSION, s01_benchmark.VARIANT, s01_benchmark.CONVERSION
        expected_hashes = frozen["file_sha256"]
    elif source == m01_benchmark.SOURCE:
        files, groups = m01_benchmark.load_source(manifest)
        splits = {group.id: m01_benchmark.membership(groups, group.id) for group in groups}
        frame = m01_benchmark.FRAME_MINUTES
        version, variant, conversion = m01_benchmark.VERSION, m01_benchmark.VARIANT, m01_benchmark.CONVERSION
        expected_hashes = frozen["file_sha256"]
    else:
        adapter = registry.dataset_adapter(source)
        if not isinstance(adapter, GroupedPrefix):
            raise ValueError(f"{source} requires an adapter for the model's action or timing inputs")
        files, groups, _ = adapter.load(manifest)
        splits = adapter.assignments(groups)
        frame = adapter.frame_minutes
        version, variant, conversion = adapter.version, adapter.variant, adapter.conversion
        expected_hashes = frozen["file_sha256"]
    hashes = {file.local_path.name: file.sha256 for file in files}
    if ((version, variant, conversion) != tuple(frozen[key] for key in ("version", "variant", "conversion"))
            or hashes != expected_hashes or splits != frozen["splits"]):
        raise ValueError("The source and acquisition splits must match the accepted A1 run")
    if frozen["task"] != "A1" or frozen["visible_action_channels"] or frozen["visible_context_keys"]:
        raise ValueError("The accepted A1 protocol must use only historical measurements")
    if (frozen["history_frames"], frozen["horizon_frames"], frozen["stride_frames"]) != (HISTORY, HORIZON, HORIZON):
        raise ValueError("The accepted A1 protocol must use the pinned forecast window")
    return frozen, groups, splits, frame


def evaluate_fold(source, method, groups, forecast, center, scale, frame):
    scores = {group.id: score(group, forecast, center, scale, frame_minutes=frame, method=method) for group in groups}
    if source == "S05":
        from . import s05_benchmark

        by_acquisition = s05_benchmark.acquisition_scores(groups, scores, (method,))
        return {"well_scores": scores, "acquisition_scores": by_acquisition}, mean(
            row[method][METRICS[0]] for row in by_acquisition.values())
    group_name = "condition_replicate_scores" if source == "S01" else "acquisition_scores"
    return {group_name: scores}, mean(row["methods"][method][METRICS[0]] for row in scores.values())


def train_data(groups, center, scale, frame, device):
    windows = [group.values[group.eligible(start), start:start + HISTORY + HORIZON]
               for group in groups for start in group.starts]
    values = np.concatenate(windows)
    normalized = torch.as_tensor(((values - center) / scale).astype(np.float32), device=device)
    window = forecast_window(normalized, frame)
    window.validate(fixed_step=True)
    return window, normalized[:, HISTORY:]


def predict(model, window, device):
    clock = window.times.to(device)
    points = []
    for start in range(0, len(window.observations), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        packed = ForecastWindow(window.observations[batch].to(device), window.observed[batch].to(device),
                                window.actions[batch].to(device), clock)
        points.append(model(packed)["point"].cpu())
    return {"point": torch.cat(points)}


def runtime_lock(method, requested_device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    packages = {"torch": str(torch.__version__), "numpy": np.__version__}
    packages.update({name: metadata.version(name) for name in DEPENDENCIES.get(method, ())})
    details = {"device": requested_device, "packages": packages, "python": platform.python_version(),
               "torch_threads": torch.get_num_threads(), "deterministic_algorithms": True}
    if requested_device == "cpu":
        return torch.device("cpu"), details
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu = next((i for i in range(torch.cuda.device_count()) if "H100" in torch.cuda.get_device_name(i)), None)
    if gpu is None:
        raise RuntimeError("The CUDA run requires a visible H100")
    torch.cuda.set_device(gpu)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    details["cuda"] = {"device_name": torch.cuda.get_device_name(gpu), "version": torch.version.cuda,
                       "cudnn": torch.backends.cudnn.version(), "allow_tf32": False,
                       "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]}
    return torch.device("cuda", gpu), details


def run(baseline, manifest, output, method, requested_device):
    registry = Registry.load()
    frozen, groups, splits, frame = load_frozen(registry, baseline, manifest)
    device, lock = runtime_lock(method, requested_device)
    source = frozen["source"]
    baseline_packages = read_document(baseline / "runtime-lock.json")["packages"]
    lock["packages"].update({name: metadata.version(name) for name in baseline_packages.keys() - {"torch", "numpy"}})
    adapter = registry.by_source[source]["adapter"]
    binding = adapter["tasks"]["A1"]
    if binding["status"] != "ready" or registry.compatibility(registry.by_source[source], registry.by_method[method], "A1") not in {
            "native", "adapted"}:
        raise ValueError(f"{source} A1 is not ready for {method}")
    method_settings = registry.method_runtimes["methods"][method]
    training = {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": STEP_SIZE,
                "optimizer": "Adam", "objective": "masked forecast mean squared error", "gradient_clip_norm": 5.0}
    original = baseline / "run-spec.json"
    adapter_module = adapter["entrypoint"].split(":", 1)[0].rsplit(".", 1)[-1] + ".py"
    modules = ("bergen_benchmark.py", "prefix_forecast.py", "prefix_models.py", "trajectory_models.py",
               "grouped_prefix.py", adapter_module)
    source_code = {name: digest(Path(__file__).with_name(name)) for name in modules}
    write_json(output / "run-spec.json", {**frozen, "methods": [method], "method_settings": method_settings["settings"],
               "method_revision": method_settings["revision"], "baseline_protocol_sha256": digest(original),
               "training": training, "source_code_sha256": source_code}, freeze=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    folds = {}
    for fold, assignments in enumerate(splits.values(), start=1):
        fold_name = f"fold-{fold}.json"
        write_json(output / fold_name, read_document(baseline / fold_name), freeze=True)
        train = [group for group in groups if assignments[str(group.id)] == "train"]
        test = [group for group in groups if assignments[str(group.id)] == "test"]
        center, scale = normalization(train)
        window, labels = train_data(train, center, scale, frame, device)
        width = len(center)
        seed = SEED + fold
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = registry.initialize_trajectory(method, observations=width, actions=0, outputs=width).to(device)
        print(f"{source} {method} fold {fold} fitting {len(labels):,} windows on {requested_device}", flush=True)
        train_windows(model, window, labels, seed=seed, batch_size=BATCH_SIZE)
        forecast = partial(predict, model.eval(), device=device)
        scores, fold_nmae = evaluate_fold(source, method, test, forecast, center, scale, frame)
        folds[str(fold)] = {method: fold_nmae}
        write_json(output / f"{method}.fold-{fold}.metrics.json", {"fold": fold, **scores,
                   "fold_nmae": folds[str(fold)], "train_center": center.tolist(), "train_scale": scale.tolist()})
        staged = output / f"{method}.fold-{fold}.pt.tmp"
        torch.save({"method": method, "fold": fold, "state_dict": model.cpu().state_dict(),
                    "feature_center": center.tolist(), "feature_scale": scale.tolist()}, staged)
        staged.replace(output / f"{method}.fold-{fold}.pt")
        print(f"{source} {method} fold {fold} nMAE {folds[str(fold)][method]:.6f}", flush=True)
    write_json(output / "summary.json", {"source": source, "task": "A1", "variant": frozen["variant"], "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=ARCHITECTURES[1:])
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    options = parser.parse_args()
    output = options.output.resolve()
    if output == options.baseline.resolve() or output == options.baseline.resolve().with_name(options.baseline.name + "-replay"):
        parser.error("select a new output directory for this method")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options.baseline.resolve(), options.manifest.resolve(), output, options.method, options.device)


if __name__ == "__main__":
    main()
