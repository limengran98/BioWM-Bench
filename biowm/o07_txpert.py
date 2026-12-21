"""Fit the pinned TxPert public GO graph model on controlled perturbation folds."""

import argparse
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform

import numpy as np
import torch

from .bergen_benchmark import write_json
from .o07_benchmark import CONTROL, SEED
from .o07_gears import evaluate, load_arrays


REVISION = "08d82eea86746b044cf7531f4ec8c5f60e1cb73f"
EPOCHS = 8
BATCH = 64
GRAPH = {"graph_type": "go", "reduce2perts": True, "mode": "top_20"}
CONTROL_MODEL = {"model_type": "mlp", "hidden_dim": 128, "dropout": 0.2, "use_batch_norm": False}
PERT_MODEL = {"model_type": "gnn", "layer_type": "gat_v2", "num_layers": 4, "hidden_dim": 32,
              "skip": "skip_cat", "dropout": 0.2, "num_heads": 2, "concat": True, "add_self_loops": True}
ARCHITECTURE = {"hidden_dim": 128, "latent_dim": 32, "use_batch_norm": False, "omit_cntr": True}


def fit(training, part, graph_dir, seed, device="cpu"):
    from gspp.data.graphmodule import GSPGraph
    from gspp.models import txpert

    if REVISION not in Path(txpert.__file__).parts:
        raise ValueError("use the pinned TxPert release source in PYTHONPATH")
    genes = sorted((set(part["training_targets"]) | set(part["heldout_targets"])) - {CONTROL})
    gene_map = {gene: i for i, gene in enumerate(genes)}
    graph = GSPGraph(gene_map, gene_map, {"go": dict(GRAPH)}, cache_dir=str(graph_dir))
    edge_index, edge_weights, nodes = graph.graph_dict["go"]
    if nodes != len(genes) or edge_index.shape[1] == 0:
        raise ValueError("the pinned GO graph has no usable edges for this fold")
    annotated = {genes[i] for i in torch.unique(edge_index).tolist()}
    controls = torch.from_numpy(training["controls"]).to(device)
    truth = torch.from_numpy(training["expression"]).to(device)
    width = truth.shape[1]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = txpert.TxPert(input_dim=width, output_dim=width, adata_output_dim=width, graph=graph, device=device,
                         cntr_model_args=dict(CONTROL_MODEL), pert_model_args=dict(PERT_MODEL), **ARCHITECTURE).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0005)

    def encode_targets(labels):
        return [[gene_map[name] if name != CONTROL else -1] for name in labels]

    labels = training["targets"]
    report = []
    for _ in range(EPOCHS):
        values = []
        model.train()
        for i in torch.randperm(len(labels), generator=generator).split(BATCH):
            prediction, mu, log_var = model(controls[i], encode_targets(labels[i.numpy()]), None)
            loss, _ = model.loss(prediction, mu, log_var, truth[i])
            if not torch.isfinite(loss):
                raise ValueError("TxPert returned a nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            values.append(float(loss.detach()))
        report.append(float(np.mean(values)))
    model.eval()

    def predict(observed):
        reference = torch.from_numpy(observed["controls"]).to(device)
        with torch.inference_mode():
            return np.concatenate([model(reference[i], encode_targets(observed["targets"][i.numpy()]), None)[0].cpu().numpy()
                                   for i in torch.arange(len(reference)).split(BATCH)])

    weights = {"state_dict": model.state_dict(), "edge_index": edge_index, "edge_weight": edge_weights,
               "perturbation_gene_order": genes}
    return predict, weights, report, sorted(set(genes) - annotated)


def run(inputs, output, graph_dir, checksum, *, device="cpu"):
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA-visible device is required for the GPU TxPert run")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    go_file = graph_dir / "go/go_top_50.csv"
    if hashlib.sha256(go_file.read_bytes()).hexdigest() != checksum:
        raise ValueError("the TxPert GO graph differs from its acquisition receipt")
    freeze = inputs / "run-spec.json"
    spec = json.loads(freeze.read_text())
    source = spec["source"]
    if source not in {"O03", "O07"} or spec["task"] != "B":
        raise ValueError("TxPert requires a registered genetic perturbation preparation")
    budgets = tuple(spec["budgets"])
    if source == "O03":
        from .o03_perturbation import BUDGETS, checked_array, checked_fold

        if budgets != BUDGETS:
            raise ValueError("O03 TxPert support budgets differ from the frozen protocol")
        for fold in spec["folds"]:
            _, _, part, index = checked_fold(inputs / f"fold-{fold}.json")
            for role in part["matrices"]:
                checked_array(inputs, part, index, role)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    packages = ("gsp", "torch", "torch-geometric", "torch-scatter", "torchvision", "numpy", "pandas", "scipy", "timm", "omegaconf")
    if source == "O03":
        packages += ("h5py",)
    runtime = {"python": platform.python_version(), "device": device, "threads": 1,
               "packages": {name: metadata.version(name) for name in packages},
               "dynamic_libraries": os.environ.get("LD_LIBRARY_PATH", "").split(":")}
    if device == "cuda":
        runtime["cuda"] = {"torch_cuda": torch.version.cuda, "device_name": torch.cuda.get_device_name(),
                           "compute_capability": list(torch.cuda.get_device_capability()),
                           "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                           "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                           "cudnn_tf32": torch.backends.cudnn.allow_tf32}
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    setup = {"model_track": "controlled_from_scratch", "upstream_revision": REVISION, "public_graph_sha256": checksum,
             "source_freeze_sha256": hashlib.sha256(freeze.read_bytes()).hexdigest(), "graph": GRAPH,
             "basal_model": CONTROL_MODEL, "perturbation_model": PERT_MODEL, "architecture": ARCHITECTURE,
             "loss": "native TxPert reconstruction", "epochs": EPOCHS, "batch_size": BATCH,
             "update": "mean prediction residual per target, equal weight per revealed support pool"}
    write_json(output / "fit-spec.json", setup, freeze=True)
    summaries = {}
    for fold, details in spec["folds"].items():
        training = load_arrays(inputs / f"fold-{fold}.fit.npz")
        predict, weights, losses, isolated = fit(training, details, graph_dir, SEED + int(fold), device)

        def reference(observed):
            return np.repeat(training["training_mean"][None, :], len(observed["targets"]), axis=0)

        scores = evaluate(inputs, fold, {"B14": predict, "mean": reference}, budgets=budgets)
        checkpoint = output / f"B14.fold-{fold}.pt"
        partial = checkpoint.with_suffix(".pt.tmp")
        torch.save({**weights, "method": "B14", "fold": int(fold), "fit_spec": setup,
                    "feature_ids": details["features"]}, partial)
        partial.replace(checkpoint)
        write_json(output / f"B14.fold-{fold}.metrics.json", {"fold": int(fold), "scores": scores,
                   "training_loss": losses, "training_cells": len(training["expression"]),
                   "query_targets": len(details["heldout_targets"]), "go_isolated_genes": isolated})
        summaries[fold] = {name: value["budget_auc"] for name, value in scores.items()}
        print("B14 fold", fold, "budget AUC", summaries[fold], flush=True)
    variant = spec["variant"] if source == "O03" else "controlled_public_go"
    write_json(output / "summary.json", {"source": source, "task": "B", "method": "B14", "variant": variant,
                                       "folds": summaries})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--graph-dir", required=True, type=Path)
    parser.add_argument("--graph-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs, args.output, args.graph_dir, args.graph_sha256, device=args.device)


if __name__ == "__main__":
    main()
