"""Fit the pinned single-line scLAMBDA model on frozen perturbation folds."""

import argparse
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import pickle
import platform

import numpy as np
import torch

from .bergen_benchmark import write_json
from .o07_benchmark import CONTROL, SEED
from .o07_gears import evaluate, load_arrays


REVISION = "a5be849797eb26e098c7002b819a5261f51dbead"
THREADS = 2
# The pinned upstream saves a final model without validation only on a ten-epoch boundary.
SETTINGS = {"multi_gene": False, "use_tg_coord": False, "training_epochs": 30,
            "batch_size": 128, "latent_dim": 30, "hidden_dim": 128}


class ArrayUnpickler(pickle.Unpickler):
    """Accept only NumPy array constructors used in the verified embedding table."""

    def find_class(self, module, name):
        classes = {("numpy", "dtype"): np.dtype, ("numpy", "ndarray"): np.ndarray,
                   ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
                   ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
                   ("numpy.core.numeric", "_frombuffer"): np.core.numeric._frombuffer}
        module = module.replace("numpy._core.", "numpy.core.")
        if (module, name) not in classes:
            raise pickle.UnpicklingError(f"unexpected embedding type {module}.{name}")
        return classes[module, name]


def read_embeddings(path, sha256, genes):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != sha256:
            raise ValueError("scLAMBDA gene embedding file differs from its acquisition receipt")
        stream.seek(0)
        data = ArrayUnpickler(stream).load()
        if stream.read(1):
            raise ValueError("extra data after the published scLAMBDA embedding table")
    if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
        raise ValueError("expected the author's gene-symbol to NumPy embedding table")
    vectors = {key: np.asarray(data[key], dtype=np.float32) for key in sorted(genes & data.keys())}
    if not vectors or any(a.shape != (3072,) or not np.isfinite(a).all() for a in vectors.values()):
        raise ValueError("scLAMBDA gene embeddings must be finite 3072-dimensional vectors")
    return vectors, len(data)


def fit(training, vectors, output, seed, device):
    from anndata import AnnData
    from sclambda import model

    if REVISION not in Path(model.__file__).parts:
        raise ValueError("set PYTHONPATH to the frozen scLAMBDA revision")
    labels = training["targets"]
    eligible = np.isin(labels, [*vectors, CONTROL])
    adata = AnnData(training["expression"][eligible].copy())
    adata.obs["condition"] = np.where(labels[eligible] == CONTROL, "ctrl", labels[eligible])
    adata.obs["split"] = "train"
    method = model.Model(adata, dict(vectors), model_path=str(output), seed=seed, **SETTINGS)
    if method.device.type != device:
        raise ValueError(f"scLAMBDA initialized on {method.device}, expected {device}")
    method.train()
    if any(parameter.device.type != device for parameter in method.Net.parameters()):
        raise ValueError(f"scLAMBDA checkpoint parameters do not all use {device}")

    def predict(inputs):
        conditions = inputs["targets"]
        predictions = np.empty_like(inputs["controls"])
        torch.manual_seed(seed + 1)
        with torch.inference_mode():
            for gene in sorted(set(conditions)):
                mask = conditions == gene
                controls = inputs["controls"][mask] - method.ctrl_mean[None, :]
                predictions[mask] = method.predict(gene, ctrl_exp=controls, return_type="cells")[gene].X
        return predictions

    checkpoint = {"state_dict": method.Net.state_dict(), "training_control_center": torch.from_numpy(method.ctrl_mean)}
    return predict, checkpoint, int(eligible.sum())


def execution_device(requested):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested not in {"auto", device}:
        raise RuntimeError(f"scLAMBDA requested {requested}, but its native backend selects {device}")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return device


def run(inputs, output, table, checksum, *, device="auto"):
    device = execution_device(device)
    if not os.environ.get("NUMBA_CACHE_DIR"):
        cache = output.parent / ".numba-cache"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(cache.resolve())
    freeze = inputs / "run-spec.json"
    spec = json.loads(freeze.read_text(encoding="utf-8"))
    source = spec["source"]
    if source not in {"O03", "O07"} or spec["task"] != "B":
        raise ValueError("scLAMBDA requires a registered genetic perturbation preparation")
    budgets = tuple(spec["budgets"])
    if source == "O03":
        from .o03_perturbation import BUDGETS, checked_array, checked_fold

        if budgets != BUDGETS:
            raise ValueError("O03 scLAMBDA support budgets differ from the frozen protocol")
        for fold in spec["folds"]:
            _, _, part, index = checked_fold(inputs / f"fold-{fold}.json")
            for role in part["matrices"]:
                checked_array(inputs, part, index, role)
    genes = set.union(*(set(f["training_targets"]) | set(f["heldout_targets"]) for f in spec["folds"].values()))
    genes.remove(CONTROL)
    vectors, published = read_embeddings(table, checksum, genes)
    query = set.union(*(set(f["heldout_targets"]) for f in spec["folds"].values()))
    missing_query = query - vectors.keys()
    if source == "O03" and missing_query:
        raise ValueError(f"scLAMBDA embeddings must cover the full O03 panel: {sorted(missing_query)}")
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    packs = ("numpy", "scipy", "pandas", "scanpy", "scikit-learn", "anndata", "torch")
    runtime = {"python": platform.python_version(), "device": device, "threads": THREADS,
               "packages": {p: metadata.version(p) for p in packs}}
    if device == "cuda":
        runtime["cuda"] = {"torch_cuda": torch.version.cuda, "device_name": torch.cuda.get_device_name(),
                           "compute_capability": list(torch.cuda.get_device_capability()),
                           "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                           "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                           "cudnn_tf32": torch.backends.cudnn.allow_tf32}
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    write_json(output / "fit-spec.json", {"source": source, "task": "B", "method": "B15", "upstream_revision": REVISION,
               "source_freeze_sha256": hashlib.sha256(freeze.read_bytes()).hexdigest(), "embedding_sha256": checksum,
               "embedding_asset": table.name, "embedding_genes_published": published, "settings": SETTINGS,
               "omitted_training_targets_without_embedding": sorted(genes - vectors.keys()),
               "query_targets_without_embedding": sorted(missing_query),
               "update": "mean prediction residual per target, equal weight per revealed support pool"}, freeze=True)
    summaries = {}
    for fold, part in spec["folds"].items():
        supported = set(part["heldout_targets"]) & vectors.keys()
        if not supported:
            raise ValueError(f"the published embedding does not cover any query target in fold {fold}")
        seed = SEED + int(fold)
        train = load_arrays(inputs / f"fold-{fold}.fit.npz")
        predict, weights, nfit = fit(train, vectors, output / f"fold-{fold}.native", seed, device)

        def reference(observed):
            return np.repeat(train["training_mean"][None, :], len(observed["targets"]), axis=0)

        scores = evaluate(inputs, fold, {"B15": predict, "mean": reference}, supported_targets=supported, budgets=budgets)
        checkpoint = output / f"B15.fold-{fold}.pt"
        partial = checkpoint.with_suffix(".pt.tmp")
        torch.save({**weights, "method": "B15", "fold": int(fold), "seed": seed,
                    "feature_ids": part["features"], "embedding_sha256": checksum}, partial)
        partial.replace(checkpoint)
        write_json(output / f"B15.fold-{fold}.metrics.json", {"fold": int(fold), "scores": scores,
                   "training_cells": nfit, "query_targets": len(part["heldout_targets"]),
                   "query_targets_scored": len(supported), "query_targets_without_embedding": sorted(
                       set(part["heldout_targets"]) - supported)})
        summaries[fold] = {name: result["budget_auc"] for name, result in scores.items()}
        print("B15 fold", fold, "budget AUC", summaries[fold], flush=True)
    summary = {"source": source, "task": "B", "method": "B15", "folds": summaries}
    if source == "O03":
        summary["variant"] = spec["variant"]
    write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs, args.output, args.embeddings, args.sha256, device=args.device)


if __name__ == "__main__":
    main()
