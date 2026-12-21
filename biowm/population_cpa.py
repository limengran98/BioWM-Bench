"""Use the native CPA continuous dose encoder for elapsed-time population forecasts."""

import argparse
import fcntl
from importlib import metadata
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch
from anndata import AnnData

from . import o01_benchmark, o02_benchmark
from .bergen_benchmark import write_json
from .evidence import read_document
from .o02_benchmark import SCORED_CELLS, SEED, file_sha256, population_distance
from .o08_cpa import FIT, REVISION, upstream


METHOD = "B11"
CONTROL = "initial"
ELAPSED = "elapsed"
MINUTES_PER_HOUR = 60
BENCHMARKS = {"O01": o01_benchmark, "O02": o02_benchmark}
SOURCE = Path(__file__).resolve().parents[1] / "persistent/biowm-share/runtime-source" / METHOD / REVISION


def runtime():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if (torch.__version__, metadata.version("torchaudio")) != ("2.0.0+cu118", "2.0.1+cu118"):
        raise RuntimeError("Use the pinned CPA CUDA runtime")
    index = next((i for i in range(torch.cuda.device_count()) if "H100" in torch.cuda.get_device_name(i)), None)
    if index is None:
        raise RuntimeError("CPA population forecasts require a visible H100")
    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    names = {item.metadata["Name"] for item in metadata.distributions()}
    packages = {name: metadata.version(name) for name in sorted(names)}
    return device, {"python": platform.python_version(), "device": "cuda", "threads": 1,
                    "packages": packages, "upstream_revision": REVISION,
                    "cuda": {"device_name": torch.cuda.get_device_name(index), "version": torch.version.cuda,
                             "allow_tf32": False, "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"]}}


class ElapsedCPA(torch.nn.Module):
    def __init__(self, model, keys, perturbation_id):
        super().__init__()
        self.model = model
        self.keys = keys
        self.register_buffer("elapsed_id", torch.tensor(perturbation_id))

    def forward(self, visible, hours):
        outputs = []
        for cells in visible.split(FIT["batch_size"]):
            ids = self.elapsed_id.expand(len(cells), 1)
            inputs = {
                self.keys.X_KEY: cells,
                self.keys.PERTURBATION_KEY: torch.zeros_like(ids),
                self.keys.PERTURBATIONS: ids,
                self.keys.PERTURBATIONS_DOSAGES: cells.new_full(ids.shape, hours),
            }
            outputs.append(self.model.get_expression(inputs, n_samples=1)["px"])
        result = torch.cat(outputs)
        if result.shape != visible.shape or not torch.isfinite(result).all():
            raise ValueError("CPA returned an invalid population forecast")
        return result


def fit_snapshots(snapshots, features, device, seed):
    """Train on measured, unpaired snapshots and training-fold validation rows."""
    cpa, keys = upstream(SOURCE)
    torch.manual_seed(seed)
    values, doses, validation = zip(*snapshots, strict=True)
    counts = [len(population) for population in values]
    hours = np.repeat(doses, counts)
    held_out = np.concatenate(validation)
    x = np.concatenate(values).astype(np.float32, copy=False)
    if x.shape != (len(hours), len(features)) or not np.isfinite(x).all() or not np.isfinite(hours).all():
        raise ValueError("Invalid CPA training coordinates")
    if (hours < 0).any() or set(hours[held_out] == 0) != {False, True} or set(hours[~held_out] == 0) != {False, True}:
        raise ValueError("Both inner splits require a measured baseline and later populations")
    obs = pd.DataFrame({"condition": np.where(hours == 0, CONTROL, ELAPSED),
                        "dose": [str(float(dose)) for dose in hours],
                        "split": np.where(held_out, "validation", "train")},
                       index=[f"cell-{i}" for i in range(len(x))])
    adata = AnnData(X=x, obs=obs, var=pd.DataFrame(index=features))
    cpa.pert_encoder = cpa.covars_encoder = cpa.pert_smiles_map = None
    cpa.setup_anndata(adata, perturbation_key="condition", control_group=CONTROL, dosage_key="dose",
                      is_count_data=False, categorical_covariate_keys=[], max_comb_len=1)
    schedule = ("epochs", "batch_size", "n_epochs_pretrain_ae", "n_epochs_adv_warmup")
    architecture = {name: value for name, value in FIT.items() if name not in schedule}
    model = cpa(adata, split_key="split", valid_split="validation", use_rdkit_embeddings=False,
                seed=seed, **architecture)
    model.train(max_epochs=FIT["epochs"], use_gpu=str(device), batch_size=FIT["batch_size"],
                save_path=False, check_val_every_n_epoch=1, early_stopping_patience=FIT["epochs"] + 1,
                deterministic=True, enable_progress_bar=False, enable_checkpointing=False, logger=False,
                plan_kwargs={name: FIT[name] for name in schedule[2:]})
    if model.runner.trainer.strategy.root_device != device:
        raise RuntimeError("CPA trained on a different device")
    history = model.epoch_history
    losses = [float(value) for value in history.loc[history["mode"] == "train", "recon_loss"]]
    if len(losses) != FIT["epochs"] or not np.isfinite(losses).all():
        raise ValueError("Invalid native CPA training history")
    return ElapsedCPA(model.module, keys, model.pert_encoder[ELAPSED]).to(device).eval(), losses


def predict(model, initial, hours, device):
    if not np.isfinite(hours) or hours <= 0:
        raise ValueError("The CPA target time must be after the initial measurement")
    return model(torch.as_tensor(initial, device=device, dtype=torch.float32), hours)


def parameters():
    source_files = (Path(__file__), Path(__file__).with_name("o08_cpa.py"))
    return {"upstream_revision": REVISION, "native_settings": FIT, "dose_unit": "elapsed hours",
            "condition_encoding": "zero-dose baseline and one continuously dosed treatment token",
            "code_sha256": {path.name: file_sha256(path) for path in source_files}}


def run(inputs, output):
    benchmark = inputs / "run-spec.json"
    frozen = read_document(benchmark)
    source = frozen["source"]
    spec = BENCHMARKS.get(source)
    if spec is None or (frozen["task"], frozen["variant"], frozen["time_unit"]) != ("A2", spec.VARIANT, "minute"):
        raise ValueError("Use the frozen O01 or O02 population preparation")
    device, lock = runtime()
    write_json(output / "runtime-lock.json", lock, freeze=True)
    descriptors = {minute: inputs / f"dataset-fold-{minute}.json" for minute in spec.FOLDS}
    write_json(output / "fit-spec.json", {"method": METHOD, **parameters(), "seed": SEED,
               "benchmark_sha256": file_sha256(benchmark), "inner_validation": "one fifth of pre-query cells per time",
               "fold_descriptor_sha256": {minute: file_sha256(path) for minute, path in descriptors.items()},
               "forecast_input": "frozen initial observed population and target elapsed time"}, freeze=True)
    folds = {}
    adapter = spec.adapter()
    for minute, desc in descriptors.items():
        names = adapter.task_card(desc, "A2", spec.VARIANT).target_features
        training = list(adapter.examples(desc, "A2", spec.VARIANT, "train"))
        first = training[0][0].observations[0]
        populations = [(first.values, first.sampled_at),
                       *((truth.value[0], truth.targets_at[0]) for _, truth in training)]
        if [time for _, time in populations] != list(spec.FOLDS[minute]) or not first.sampled_at < minute:
            raise ValueError(f"Unexpected training clock in {source} fold {minute}")
        seed = SEED + minute
        rng = np.random.default_rng(seed)
        snapshots = []
        for cells, time in populations:
            validation = np.zeros(len(cells), dtype=bool)
            validation[rng.permutation(len(cells))[:len(cells) // 5]] = True
            snapshots.append((cells, (time - first.sampled_at) / MINUTES_PER_HOUR, validation))
        model, losses = fit_snapshots(snapshots, names, device, seed)
        visible_rows = rng.choice(len(first.values), SCORED_CELLS, replace=False)
        with torch.inference_mode():
            samples = predict(model, first.values[visible_rows], (minute - first.sampled_at) / MINUTES_PER_HOUR, device).cpu()
        (_, truth), = adapter.examples(desc, "A2", spec.VARIANT, "test")
        metrics = {METHOD: population_distance(truth.value[0], samples.numpy())}
        write_json(output / f"{METHOD}.fold-{minute}.metrics.json", {"target_minute": minute,
                   "energy_distance": metrics, "scored_cells": len(samples), "training_losses": losses})
        checkpoint = output / f"{METHOD}.fold-{minute}.pt"
        staged = checkpoint.with_suffix(".pt.tmp")
        torch.save({"method": METHOD, "target_minute": minute, "state_dict": model.cpu().state_dict(),
                    "prediction_sample": samples, "selected_features": names}, staged)
        staged.replace(checkpoint)
        folds[minute] = metrics
        print(METHOD, source, minute, metrics, flush=True)
    write_json(output / "summary.json", {"source": source, "task": "A2", "method": METHOD,
                                        "variant": spec.VARIANT, "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve().parent != args.inputs.resolve():
        parser.error("Choose a run subdirectory inside the frozen experiment")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
