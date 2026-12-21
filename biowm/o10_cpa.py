"""Evaluate native CPA on the frozen O10 held-out-donor cytokine task."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from anndata import AnnData

from .bergen_benchmark import write_json
from .evidence import read_document
from .metrics import budget_auc
from .o02_benchmark import file_sha256
from .o08_cpa import FIT, REVISION, upstream
from .o10_benchmark import CONTROL, SEED, SUPPORT_BUDGETS, VARIANT, adapter, energy, load_matrix
from .population_cpa import METHOD, SOURCE, runtime


def fit_model(training, conditions, features, device, seed):
    cpa, keys = upstream(SOURCE)
    torch.manual_seed(seed)
    donors, n_conditions, cells, width = training.shape
    if donors < 2 or n_conditions != len(conditions) or width != len(features):
        raise ValueError("Invalid O10 CPA training donor, treatment, or feature axes")
    cells_per_donor = n_conditions * cells
    condition_doses = np.where(np.asarray(conditions) == CONTROL, "0.0", "1.0")
    obs_data = {"condition": np.tile(np.repeat(conditions, cells), donors),
                "dose": np.tile(np.repeat(condition_doses, cells), donors),
                "split": np.repeat(["train"] * (donors - 1) + ["validation"], cells_per_donor)}
    x = training.reshape(-1, width).astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite O10 native CPA training coordinates")
    adata = AnnData(X=x, obs=pd.DataFrame(obs_data, index=[f"cell-{row}" for row in range(len(x))]),
                    var=pd.DataFrame(index=features))
    cpa.pert_encoder = cpa.covars_encoder = cpa.pert_smiles_map = None
    cpa.setup_anndata(adata, perturbation_key="condition", control_group=CONTROL, dosage_key="dose",
                      is_count_data=False, categorical_covariate_keys=[], max_comb_len=1)
    schedule = ("epochs", "batch_size", "n_epochs_pretrain_ae", "n_epochs_adv_warmup")
    model = cpa(adata, split_key="split", valid_split="validation", use_rdkit_embeddings=False, seed=seed,
                **{name: value for name, value in FIT.items() if name not in schedule})
    model.train(max_epochs=FIT["epochs"], use_gpu=str(device), batch_size=FIT["batch_size"],
                save_path=False, check_val_every_n_epoch=1, early_stopping_patience=FIT["epochs"] + 1,
                deterministic=True, enable_progress_bar=False, enable_checkpointing=False, logger=False,
                plan_kwargs={name: FIT[name] for name in schedule[2:]})
    if model.runner.trainer.strategy.root_device != device or any(name not in model.pert_encoder for name in conditions):
        raise RuntimeError("The native CPA device or encoded cytokine panel differs from the fold")
    history = model.epoch_history
    losses = [float(value) for value in history.loc[history["mode"] == "train", "recon_loss"]]
    if len(losses) != FIT["epochs"] or not np.isfinite(losses).all():
        raise ValueError("Invalid native CPA training history")
    model.module.to(device).eval()
    return model, keys, losses


def forecast(model, keys, initial, conditions, device):
    """Predict the fixed cytokine panel from the held-out donor's permitted PBS sample."""
    control = torch.as_tensor(initial, device=device, dtype=torch.float32)
    ids = torch.as_tensor([model.pert_encoder[name] for name in conditions], device=device)
    perts = ids.repeat_interleave(len(control)).unsqueeze(1)
    references = control.repeat(len(conditions), 1)
    dose = torch.ones_like(perts, dtype=torch.float32)
    dose[:len(control)] = 0
    result = []
    with torch.inference_mode():
        for batch in torch.arange(len(references), device=device).split(FIT["batch_size"]):
            tensors = {keys.X_KEY: references[batch], keys.PERTURBATION_KEY: torch.zeros_like(perts[batch]),
                       keys.PERTURBATIONS: perts[batch], keys.PERTURBATIONS_DOSAGES: dose[batch]}
            result.append(model.module.get_expression(tensors, n_samples=1)["px"])
        prediction = torch.cat(result).reshape(len(conditions), *control.shape).cpu().numpy()
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite native CPA forecast on O10")
    return prediction


def score_donor(predicted, outcomes, mean, spec):
    support, query = spec["support_condition_indices"], spec["query_condition_indices"]
    baseline = np.broadcast_to(mean, outcomes.shape)
    result = {}
    for method, estimates in ((METHOD, predicted), ("mean", baseline)):
        points = []
        for budget in SUPPORT_BUDGETS:
            observed = support[:budget]
            correction = (outcomes[observed] - estimates[observed]).mean(axis=(0, 1)) if budget else 0.0
            scores = {spec["conditions"][i]: energy(outcomes[i], np.maximum(estimates[i] + correction, 0.0)) for i in query}
            points.append({"budget": budget, "score": float(np.mean(list(scores.values()))), "query_conditions": scores})
        result[method] = {"curve": points, "budget_auc": budget_auc([(p["budget"], p["score"]) for p in points],
                                                                   max_budget=SUPPORT_BUDGETS[-1])}
    return result


def run(inputs, output):
    benchmark = inputs / "run-spec.json"
    spec = read_document(benchmark)
    if (spec["source"], spec["task"], spec["variant"], tuple(spec["eligible_support_budgets"])) != (
            "O10", "B", VARIANT, SUPPORT_BUDGETS) or spec["conditions"][0] != CONTROL:
        raise ValueError("CPA requires the frozen O10 matched-PBS donor experiment")
    device, lock = runtime()
    files = ("o10_cpa.py", "o10_benchmark.py", "population_cpa.py", "o08_cpa.py")
    setup = {"method": METHOD, "upstream_revision": REVISION, "benchmark_sha256": file_sha256(benchmark),
             "source_code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in files},
             "training": FIT, "validation": "last donor in the frozen training order",
             "input": "the query donor's 32 observed PBS cells and fixed cytokine identity",
             "support_update": "mean residual over the revealed donor cytokines, constrained to nonnegative abundance",
             "seed": SEED}
    write_json(output / "fit-spec.json", setup, freeze=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    data = adapter()
    summaries = {}
    for detail in spec["folds"]:
        fold = detail["fold"]
        _, _, _, checked = data.load_fold(inputs / f"dataset-fold-{fold}.json")
        if checked != detail:
            raise ValueError("O10 fold descriptor does not match the common preparation")
        training = load_matrix(inputs, detail, "fit")
        if len(training) != len(detail["training_donors"]):
            raise ValueError("O10 training donor list and matrix differ")
        model, keys, losses = fit_model(training, spec["conditions"], detail["features"], device, SEED + fold)
        tests = load_matrix(inputs, detail, "test")
        if len(tests) != len(detail["query_donors"]):
            raise ValueError("O10 query donor list and matrix differ")
        mean = training[:, 1:].mean(axis=(0, 1, 2))
        donors = {}
        for donor, observed in zip(detail["query_donors"], tests, strict=True):
            predicted = forecast(model, keys, observed[0], spec["conditions"], device)
            donors[donor] = score_donor(predicted, observed, mean, spec)
        metrics = {method: float(np.mean([row[method]["budget_auc"] for row in donors.values()]))
                   for method in (METHOD, "mean")}
        write_json(output / f"{METHOD}.fold-{fold}.metrics.json", {"fold": fold, "donors": donors,
                   "mean_budget_auc": metrics, "training_losses": losses, "validation_donor": detail["training_donors"][-1]})
        checkpoint = output / f"{METHOD}.fold-{fold}.pt"
        staged = checkpoint.with_suffix(".pt.tmp")
        torch.save({"method": METHOD, "fold": fold, "state_dict": model.module.cpu().state_dict(),
                    "perturbation_codes": model.pert_encoder, "feature_ids": detail["features"]}, staged)
        staged.replace(checkpoint)
        summaries[fold] = metrics
        print("O10", METHOD, "fold", fold, metrics, flush=True)
    write_json(output / "summary.json", {"source": "O10", "task": "B", "method": METHOD,
                                        "variant": VARIANT, "folds": summaries})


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
