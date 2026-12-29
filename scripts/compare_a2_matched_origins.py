"""Score existing A2 models and persistence from identical observed cells."""

import argparse
import fcntl
from importlib import metadata
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.o02_benchmark import (
    GAGA_SETTINGS, MIOFLOW_MODEL, MIOFLOW_REVISION, PCA_COMPONENTS,
    SCNODE_REVISION, SCNODE_SETTINGS, SEED, file_sha256,
)
from biowm.prefix_models import runtime_lock
from scripts.compare_a2_snapshot_anchors import INPUTS, load_populations


RUNS = {"B09": "B09", "B10": "B10", "B11": "B11-elapsed-h100", "B13": "B13-time-h100"}


def runtime(method):
    if method == "B11":
        from biowm.population_cpa import runtime as cpa_runtime

        return cpa_runtime()
    if method == "B13":
        from biowm.population_state import runtime as state_runtime

        return state_runtime()
    device, lock = runtime_lock(method, "cuda")
    for package in ("scipy", "torchdiffeq"):
        lock["packages"][package] = metadata.version(package)
    return device, lock


def make_predictor(method, genes, weights, device):
    if method == "B09":
        from optim import running

        if SCNODE_REVISION not in Path(running.__file__).parts:
            raise ValueError("Expected the pinned scNODE revision")
        model = running.constructscNODEModel(genes, **SCNODE_SETTINGS).to(device).eval()
        model.load_state_dict(weights)

        def predict(visible, clock, seed):
            mu, sigma = model.latent_encoder(visible)
            generator = torch.Generator(device=device).manual_seed(seed)
            # Draw one latent state per shared visible cell.
            noise = torch.randn(mu.shape, generator=generator, device=device, dtype=mu.dtype)
            return model.obs_decoder(model.diffeq_decoder(mu + sigma * noise, clock)[:, -1])

    elif method == "B10":
        from mioflow import gaga
        from mioflow.core.models.ode_model import ODEFunc
        from torchdiffeq import odeint

        if MIOFLOW_REVISION not in Path(gaga.__file__).parts:
            raise ValueError("Expected the pinned MIOFlow revision")
        latent_dim = GAGA_SETTINGS["latent_dim"]
        encoder = gaga.Autoencoder(PCA_COMPONENTS, latent_dim).to(device).eval()
        ode = ODEFunc(latent_dim, MIOFLOW_MODEL["hidden_dim"]).to(device).eval()
        encoder.load_state_dict(weights["gaga"])
        ode.load_state_dict(weights["ode"])
        pca, center, input_mean, input_sd, latent_mean, latent_sd = (
            weights[name].to(device) for name in ("pca_components", "pca_mean", "gaga_input_mean",
                                                  "gaga_input_scale", "latent_mean", "latent_scale")
        )

        def predict(visible, clock, seed):
            pca_inputs = (visible - center) @ pca.T
            scaled = ((pca_inputs - input_mean) / input_sd).float()
            latent = ((encoder.encode(scaled) - latent_mean) / latent_sd).float()
            endpoint = odeint(ode, latent, clock)[-1]
            decoded = encoder.decode((endpoint * latent_sd + latent_mean).float())
            return (decoded * input_sd + input_mean).float() @ pca + center

    elif method == "B11":
        from biowm.population_cpa import ElapsedCPA, FIT, SOURCE, upstream

        _, keys = upstream(SOURCE)
        from cpa._module import CPAModule

        keys.PERTURBATION_KEY = "condition"
        keys.PERTURBATION_DOSAGE_KEY = "dose"
        keys.MAX_COMB_LENGTH = 1
        schedule = {"epochs", "batch_size", "n_epochs_pretrain_ae", "n_epochs_adv_warmup"}
        params = {name: value for name, value in FIT.items() if name not in schedule}
        n_perts = weights["model.pert_network.pert_embedding.weight"].shape[0]
        module = CPAModule(n_genes=genes, n_perts=n_perts, covars_encoder={}, **params)
        model = ElapsedCPA(module, keys, int(weights["elapsed_id"])).to(device).eval()
        model.load_state_dict(weights)

        def predict(visible, clock, seed):
            return model(visible, float(clock[-1] - clock[0]))

    else:
        from biowm.population_state import CELL_SET, make_state_model

        model = make_state_model(genes, CELL_SET, 1, device).eval()
        model.load_state_dict(weights)

        def predict(visible, clock, seed):
            cells = visible.reshape(-1, CELL_SET, genes)
            hours = cells.new_full((*cells.shape[:2], 1), float(clock[-1] - clock[0]))
            return model({"ctrl_cell_emb": cells, "pert_emb": hours}).reshape_as(visible)

    return predict


def distance(truth, predicted, truth_within):
    if predicted.shape != truth.shape or not predicted.isfinite().all():
        raise ValueError("Prediction does not match the frozen population shape")
    predicted = predicted.double()
    cross = torch.cdist(truth, predicted, compute_mode="donot_use_mm_for_euclid_dist").mean()
    within = torch.cdist(predicted, predicted, compute_mode="donot_use_mm_for_euclid_dist").mean()
    return float((2 * cross - truth_within - within).clamp_min(0))


def original_indices(method, seed, times, fit_cells, scored_cells):
    rng = np.random.default_rng(seed)
    if method == "B11":
        for _ in times:
            rng.permutation(fit_cells)
    if method == "B13":
        from biowm.population_state import BATCH, CELL_SET, STEPS

        for _ in range(STEPS):
            rng.integers(1, len(times), size=BATCH)
            for _ in range(2 * BATCH):
                rng.choice(fit_cells, CELL_SET, replace=False)
    return rng.choice(fit_cells, scored_cells, replace=False)


@torch.inference_mode()
def score_fold(inputs, spec, label, method, draws, device):
    fold = spec["folds"][label]
    target = int(label)
    times = fold["train_minutes"]
    individuals = {cell for ids in fold["train_cell_ids"].values() for cell in ids}
    if times != sorted(set(times)) or times[0] != 0 or times[-1] >= target or individuals.intersection(fold["test_cell_ids"]):
        raise ValueError("A2 requires ordered, disjoint pre-target snapshots")
    descriptor = read_document(inputs / f"dataset-fold-{label}.json")
    truth, = load_populations(inputs / f"fold-{label}.truth.npz", descriptor, ["expression"])
    populations = load_populations(inputs / f"fold-{label}.fit.npz", descriptor, [f"t{times[0]}", f"t{times[-1]}"])
    x = [torch.as_tensor(population, device=device) for population in populations]
    y = torch.as_tensor(truth, device=device, dtype=torch.float64)
    prior_run = inputs / RUNS[method]
    checkpoint = prior_run / f"{method}.fold-{label}.pt"
    replay = inputs / f"{RUNS[method]}-replay" / checkpoint.name
    if not equal_checkpoint(checkpoint, replay):
        raise ValueError(f"Archived checkpoints disagree for {method} {label}")
    archive = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (archive["method"], archive["target_minute"]) != (method, target):
        raise ValueError("Checkpoint method or fold does not match")
    predictor = make_predictor(method, y.shape[1], archive["state_dict"], device)
    truth_within = torch.cdist(y, y, compute_mode="donot_use_mm_for_euclid_dist").mean()
    reported = read_document(prior_run / f"{method}.fold-{label}.metrics.json")["energy_distance"][method]
    restored = distance(y, archive["prediction_sample"].to(device), truth_within)
    np.testing.assert_allclose(restored, reported, rtol=1e-8, atol=1e-9)
    clocks = [torch.tensor((*timepoints, target), dtype=torch.float32, device=device) / 60
              for timepoints in (times, times[-1:])]
    if method != "B09":
        # Recover the original first-anchor draw to check the reconstructed predictor.
        seed = SEED + target
        rows_from_archive = original_indices(method, seed, times, len(x[0]), len(y))
        first_prediction = predictor(x[0][torch.as_tensor(rows_from_archive, device=device)], clocks[0], seed)
        np.testing.assert_allclose(first_prediction.cpu().numpy(), archive["prediction_sample"].numpy(),
                                   rtol=4e-4, atol=3e-4)
    rows = []
    for draw in range(draws):
        seed = SEED + target + draw
        for anchor, population, clock in zip(("first", "latest"), x, clocks, strict=True):
            indices = np.random.default_rng(seed).choice(len(population), len(truth), replace=False)
            visible = population[torch.as_tensor(indices, device=device)]
            forecast = predictor(visible, clock, seed)
            rows.append({"anchor": anchor, "seed": seed, "anchor_minute": int(round(float(clock[0]) * 60)),
                         "model": distance(y, forecast, truth_within),
                         "persistence": distance(y, visible, truth_within)})
    return {"target_minute": target, "scored_cells": len(truth), "draws": rows,
            "archived_prediction_score": restored, "checkpoint_sha256": file_sha256(checkpoint)}


def run(runs, output, method, draws):
    device, lock = runtime(method)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    inputs = {source: runs / source / name for source, name in INPUTS.items()}
    write_json(output / "run-spec.json", {
        "task": "A2", "method": method, "draws_per_fold": draws,
        "protocol_hashes": {source: file_sha256(path / "run-spec.json") for source, path in inputs.items()},
        "source_code_sha256": file_sha256(Path(__file__)), "cohort": "Same sampled cells per method and persistence",
        "prediction": {
            "B09": "Frozen time flow and one latent draw per visible cell",
            "B10": "Frozen time flow, embedding and decoder on the original absolute clock",
            "B11": "Zero-origin-trained CPA transferred at inference using target minus anchor as elapsed dose",
            "B13": "Zero-origin-trained State transferred at inference using target minus anchor as elapsed condition",
        }[method],
    }, freeze=True)
    results = {}
    for source, path in inputs.items():
        spec = read_document(path / "run-spec.json")
        if (spec["source"], spec["task"], spec["time_unit"]) != (source, "A2", "minute"):
            raise ValueError("Expected a frozen minute-clock A2 origin protocol")
        folds = results[source] = {}
        for label in sorted(spec["folds"], key=int):
            result = score_fold(path, spec, label, method, draws, device)
            result["anchor_means"] = {
                anchor: {metric: mean(row[metric] for row in result["draws"] if row["anchor"] == anchor)
                         for metric in ("model", "persistence")}
                for anchor in ("first", "latest")
            }
            folds[label] = result
            write_json(output / f"{source}.fold-{label}.metrics.json", result)
            print(method, source, label, result["anchor_means"], flush=True)
    write_json(output / "summary.json", {"method": method, "sources": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=RUNS, required=True)
    parser.add_argument("--draws", type=int, default=32)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.draws < 1 or output.is_relative_to(args.runs.resolve()):
        parser.error("Provide a positive draw count and an output outside the indexed runs")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.runs.resolve(), output, args.method, args.draws)


if __name__ == "__main__":
    main()
