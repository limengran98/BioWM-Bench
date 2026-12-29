"""Replay GEARS on O03's unseen guides and a fixed one-library support budget."""

import argparse
import fcntl
from importlib import metadata
import os
from pathlib import Path
import platform
import tarfile

import numpy as np
import pandas as pd
import torch

from .bergen_benchmark import write_json
from .o02_benchmark import SEED, file_sha256
from .o03_perturbation import BUDGETS, SOURCE, VARIANT, checked_array, checked_fold
from .o07_gears import BATCH_SIZE, EPOCHS, GRAPH_NEIGHBORS, LEARNING_RATE, MODEL, REVISION, THREADS, evaluate, fit_gears


METHOD = "B12"
GO_NAME = "go_essential_all.tar.gz"
GO_SHA256 = "98a14a60e8b76f76fd172570d023a6036775f151604ec01340b3fec7d36693da"


def runtime():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0 before running GEARS")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu = next((i for i in range(torch.cuda.device_count()) if "H100" in torch.cuda.get_device_name(i)), None)
    if gpu is None:
        raise RuntimeError("O03 GEARS requires a visible H100")
    torch.cuda.set_device(gpu)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    packages = ("numpy", "scipy", "pandas", "torch", "torch-geometric", "scanpy", "scikit-learn")
    return {"python": platform.python_version(), "device": "cuda", "threads": THREADS,
            "packages": {name: metadata.version(name) for name in packages},
            "cuda": {"version": torch.version.cuda, "device_name": torch.cuda.get_device_name(gpu),
                     "allow_tf32": False, "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"]}}


def run(inputs, output, graph):
    if graph.name != GO_NAME or file_sha256(graph) != GO_SHA256:
        raise ValueError("GEARS requires the verified upstream default GO graph")
    with tarfile.open(graph, "r:gz") as archive:
        member = archive.getmember("./go_essential_all/go_essential_all.csv")
        if not member.isfile():
            raise ValueError("Invalid archive member for the GEARS GO graph")
        go = pd.read_csv(archive.extractfile(member))
    write_json(output / "runtime-lock.json", runtime(), freeze=True)
    sources = (Path(__file__), Path(__file__).with_name("o07_gears.py"))
    write_json(output / "fit-spec.json", {"method": METHOD, "upstream_revision": REVISION,
               "benchmark_spec_sha256": file_sha256(inputs / "run-spec.json"),
               "source_code_sha256": {path.name: file_sha256(path) for path in sources},
               "go_graph_sha256": GO_SHA256, "go_neighbor_cap": GRAPH_NEIGHBORS,
               "parameters": {**MODEL, "device": "cuda"}, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
               "learning_rate": LEARNING_RATE, "coexpression_fit": "initial training cells only",
               "budgets": BUDGETS, "update": "mean prediction residual per guide after revealing the support library"},
               freeze=True)
    folds = {}
    for index in range(1, 7):
        spec, _, fold, checked_index = checked_fold(inputs / f"fold-{index}.json")
        if checked_index != index or tuple(spec["budgets"]) != BUDGETS:
            raise ValueError("O03 B input folds or support budgets differ from the frozen protocol")
        for role in fold["matrices"]:
            checked_array(inputs, fold, index, role)
        training = checked_array(inputs, fold, index, "fit")
        predict, weights, losses, go_targets = fit_gears(training, fold, go, SEED + index, "cuda")

        def reference(observed):
            return np.broadcast_to(training["training_mean"], observed["controls"].shape)

        scores = evaluate(inputs, index, {METHOD: predict, "mean": reference}, budgets=BUDGETS)
        folds[index] = {name: result["budget_auc"] for name, result in scores.items()}
        checkpoint = output / f"{METHOD}.fold-{index}.pt"
        staged = checkpoint.with_suffix(".pt.tmp")
        torch.save({**weights, "fold": index, "features": fold["features"], "seed": SEED + index}, staged)
        staged.replace(checkpoint)
        write_json(output / f"{METHOD}.fold-{index}.metrics.json", {"fold": index, "scores": scores,
                   "training_loss": losses, "query_targets": fold["heldout_targets"], "libraries": fold["libraries"],
                   "query_targets_without_go_neighbors": sorted(set(fold["heldout_targets"]) - go_targets)})
        print(SOURCE, METHOD, "fold", index, "budget AUC", folds[index], flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "B", "method": METHOD,
                                        "variant": VARIANT, "folds": folds})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--go-graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().parent != args.inputs.resolve():
        parser.error("Choose an output subdirectory of the frozen O03 B preparation")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs.resolve(), args.output.resolve(), args.go_graph.resolve())
