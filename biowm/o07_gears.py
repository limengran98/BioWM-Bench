"""Train the frozen GEARS implementation and run the O07 support-budget curve."""

import argparse
from collections import defaultdict
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
from statistics import mean
import tarfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .bergen_benchmark import write_json
from .metrics import budget_auc
from .o02_benchmark import population_distance
from .o07_benchmark import CONTROL, SEED


REVISION = "f374e43e197b295016d80395d7a54ddb81cc6769"
EPOCHS = 6
BATCH_SIZE = 48
THREADS = 2
LEARNING_RATE = 0.001
GRAPH_NEIGHBORS = 20
MODEL = {"hidden_size": 64, "num_go_gnn_layers": 1, "num_gene_gnn_layers": 1,
         "decoder_hidden_size": 16, "uncertainty": False, "no_perturb": False, "device": "cpu"}


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive.items())


def go_graph(frame, genes, network):
    usable = frame.source.isin(genes) & frame.target.isin(genes)
    edges = frame.loc[usable].sort_values(["target", "importance", "source"], ascending=[True, False, True])
    go_nodes = set(edges.source) | set(edges.target)
    loops = pd.DataFrame({"source": genes, "target": genes, "importance": 1.0})
    edges = pd.concat((edges, loops), ignore_index=True).drop_duplicates(["source", "target"])
    edges = edges.sort_values(["target", "importance", "source"], ascending=[True, False, True])
    graph = network(edges.groupby("target", sort=False).head(GRAPH_NEIGHBORS + 1), genes,
                    {gene: i for i, gene in enumerate(genes)})
    return graph, go_nodes


def coexpression_graph(expression, features, network, correlation):
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.nan_to_num(np.abs(correlation(expression, expression)))
    rows = []
    for target, gene in enumerate(features):
        ordered = np.argsort(-weights[target], kind="stable")[:GRAPH_NEIGHBORS + 1]
        rows.extend((features[index], gene, float(weights[target, index])) for index in ordered
                    if weights[target, index] > 0.4)
    edges = pd.DataFrame(rows, columns=["source", "target", "importance"])
    return network(edges, features, {gene: i for i, gene in enumerate(features)})


def batch(controls, labels, gene_map):
    rows, width = controls.shape
    return SimpleNamespace(x=controls.reshape(-1, 1), batch=torch.arange(rows, device=controls.device).repeat_interleave(width),
                           pert_idx=[[gene_map[name]] if name != CONTROL else [-1] for name in labels])


def fit_gears(training, fold_spec, go, seed, device="cpu"):
    from gears.model import GEARS_Model
    from gears.utils import GeneSimNetwork, loss_fct, np_pearson_cor
    import gears.model

    if REVISION not in Path(gears.model.__file__).parts:
        raise ValueError("set PYTHONPATH to the frozen GEARS revision")
    genes = sorted((set(fold_spec["training_targets"]) | set(fold_spec["heldout_targets"])) - {CONTROL})
    gene_map = {gene: index for index, gene in enumerate(genes)}
    labels = training["targets"]
    native_conditions = np.where(labels == CONTROL, "ctrl", labels)
    expression = training["expression"]
    controls = torch.from_numpy(training["controls"]).to(device)
    real = torch.from_numpy(expression).to(device)
    go_network, go_nodes = go_graph(go, genes, GeneSimNetwork)
    co = coexpression_graph(expression[labels != CONTROL], fold_spec["features"], GeneSimNetwork, np_pearson_cor)
    graph = {"G_go": go_network.edge_index, "G_go_weight": go_network.edge_weight,
             "G_coexpress": co.edge_index, "G_coexpress_weight": co.edge_weight}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GEARS_Model({**MODEL, **graph, "device": device, "num_genes": real.shape[1], "num_perts": len(genes)}).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=0.5)
    filtered = {name: np.flatnonzero(np.any(expression[labels == name] > 0, axis=0))
                for name in sorted(set(labels) - {CONTROL})}
    control_center = real[labels == CONTROL].mean(dim=0)
    losses = []
    for epoch in range(EPOCHS):
        model.train()
        current = []
        for chunk in np.array_split(rng.permutation(len(labels)), len(labels) // BATCH_SIZE):
            optim.zero_grad()
            predicted = model(batch(controls[chunk], labels[chunk], gene_map))
            loss = loss_fct(predicted, real[chunk], native_conditions[chunk], ctrl=control_center,
                            direction_lambda=1e-3, dict_filter=filtered)
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
            optim.step()
            current.append(float(loss.detach()))
        scheduler.step()
        value = mean(current)
        if not np.isfinite(value):
            raise ValueError("GEARS training produced a nonfinite loss")
        losses.append(value)
        print(f"GEARS epoch {epoch + 1}/{EPOCHS} training loss {value:.6f}", flush=True)
    model.eval()

    def predict(inputs):
        controls = torch.from_numpy(inputs["controls"]).to(device)
        labels = inputs["targets"]
        with torch.inference_mode():
            return np.concatenate([model(batch(controls[i:i+BATCH_SIZE], labels[i:i+BATCH_SIZE], gene_map)).cpu().numpy()
                                   for i in range(0, len(labels), BATCH_SIZE)])

    weights = {"state_dict": model.state_dict(), "graphs": graph, "perturbation_gene_order": genes}
    return predict, weights, losses, go_nodes


def evaluate(inputs, fold, predictors, *, supported_targets=None, budgets=(0, 1, 2)):
    def measured(stage):
        observed = load_arrays(inputs / f"fold-{fold}.{stage}-inputs.npz")
        outcomes = load_arrays(inputs / f"fold-{fold}.{stage}-truth.npz")["expression"]
        if supported_targets is not None:
            mask = np.isin(observed["targets"], sorted(supported_targets))
            observed = {key: value[mask] for key, value in observed.items()}
            outcomes = outcomes[mask]
        return observed, outcomes

    query, truth = measured("query")
    labels = query["targets"]
    grouping = {gene: labels == gene for gene in sorted(set(labels))}
    by_method = {}
    for method, predict in predictors.items():
        base = predict(query)
        residuals = defaultdict(list)
        points = []
        for budget in budgets:
            if budget:
                support, targeted = measured(f"support-{budget}")
                residual = targeted - predict(support)
                for gene in grouping:
                    selected = residual[support["targets"] == gene]
                    if not len(selected):
                        raise ValueError(f"target {gene} missing from support pool {budget}")
                    residuals[gene].append(selected.mean(axis=0))
            values = {}
            for gene, mask in grouping.items():
                correction = np.mean(residuals[gene], axis=0) if budget else 0
                values[gene] = population_distance(truth[mask], base[mask] + correction)
            points.append({"budget": budget, "query_macro_energy": mean(values.values()), "by_target": values})
        auc = budget_auc([(p["budget"], p["query_macro_energy"]) for p in points], max_budget=budgets[-1])
        by_method[method] = {"budget_auc": auc, "points": points}
    return by_method


def run(inputs, output, graph, expected_sha256, *, device="cpu"):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("run GEARS with PYTHONHASHSEED=0 for deterministic upstream loss accumulation")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA-visible device is required for the GPU GEARS run")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    digest = hashlib.sha256(graph.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError("the public GO graph differs from the verified copy")
    if graph.name.endswith(".tar.gz"):
        with tarfile.open(graph, "r:gz") as archive:
            member = archive.getmember("./go_essential_all/go_essential_all.csv")
            if not member.isfile():
                raise ValueError("invalid GEARS GO graph archive member")
            frame = pd.read_csv(archive.extractfile(member))
    else:
        frame = pd.read_csv(graph)
    spec = json.loads((inputs / "run-spec.json").read_text(encoding="utf-8"))
    if spec["source"] != "O07" or spec["budgets"] != [0, 1, 2]:
        raise ValueError("expected the O07-B support-budget freeze")
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    write_json(output / "fit-spec.json", {"source_freeze_sha256": hashlib.sha256((inputs / "run-spec.json").read_bytes()).hexdigest(),
               "source": "O07", "task": "B", "method": "B12", "upstream_revision": REVISION,
               "go_graph_sha256": digest, "go_graph_file": graph.name, "go_neighbor_cap": GRAPH_NEIGHBORS,
               "go_minimum_for_unmapped_targets": "self-loop", "coexpression_weight_threshold": 0.4,
               "coexpression_fit": "initial training cells only", "parameters": {**MODEL, "device": device},
               "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
               "update": "mean prediction residual per target, equal weight per revealed support pool"}, freeze=True)
    packages = ("numpy", "scipy", "pandas", "torch", "torch-geometric", "scanpy", "scikit-learn")
    runtime = {"python": platform.python_version(), "device": device, "threads": THREADS,
               "packages": {name: metadata.version(name) for name in packages}}
    if device == "cuda":
        runtime["cuda"] = {"torch_cuda": torch.version.cuda, "device_name": torch.cuda.get_device_name(),
                           "compute_capability": list(torch.cuda.get_device_capability()),
                           "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                           "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                           "cudnn_tf32": torch.backends.cudnn.allow_tf32}
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    summaries = {}
    for fold, fold_spec in spec["folds"].items():
        train = load_arrays(inputs / f"fold-{fold}.fit.npz")
        seed = SEED + int(fold)
        predictor, weights, losses, go_nodes = fit_gears(train, fold_spec, frame, seed, device)

        def reference(observed):
            return np.repeat(train["training_mean"][None, :], len(observed["targets"]), axis=0)

        scores = evaluate(inputs, fold, {"B12": predictor, "mean": reference})
        checkpoint = output / f"B12.fold-{fold}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({**weights, "seed": seed, "method": "B12", "fold": int(fold),
                    "feature_ids": fold_spec["features"]}, temporary)
        temporary.replace(checkpoint)
        results = {"fold": int(fold), "scores": scores, "training_loss_by_epoch": losses,
                   "training_cells": len(train["targets"]), "query_targets": len(fold_spec["heldout_targets"]),
                   "targets_without_external_go_nodes": sorted(set(fold_spec["heldout_targets"]) - go_nodes)}
        write_json(output / f"B12.fold-{fold}.metrics.json", results)
        summaries[fold] = {method: row["budget_auc"] for method, row in scores.items()}
        print("B12 fold", fold, "budget AUC", summaries[fold], flush=True)
    write_json(output / "summary.json", {"source": "O07", "task": "B", "method": "B12", "folds": summaries})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--go-graph", "--go-csv", type=Path, required=True)
    parser.add_argument("--go-sha256", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs, args.output, args.go_graph, args.go_sha256, device=args.device)


if __name__ == "__main__":
    main()
