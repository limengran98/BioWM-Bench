"""Evaluate native State on the frozen O08 two-known-constituent combination task."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .metrics import budget_auc
from .o02_benchmark import file_sha256, population_distance
from .o08_adapter import VARIANT, adapter
from .o08_benchmark import SEED
from .o10_benchmark import LAYERS, METHOD, STATE_REVISION, WIDTH, make_state_model
from .population_state import BATCH, CELL_SET, LEARNING_RATE, STEPS, WEIGHT_DECAY, runtime


BUDGETS = (0, 1, 2)


def constituents(request):
    return tuple(sorted(action.value for action in request.actions))


def condition_vector(request, vocabulary):
    output = np.zeros(len(vocabulary), dtype=np.float32)
    for name in constituents(request):
        output[vocabulary[name]] = 1
    return output


def transform(model, controls, conditions):
    expanded = conditions.unsqueeze(1).expand(-1, CELL_SET, -1)
    return model({"ctrl_cell_emb": controls, "pert_emb": expanded}).reshape_as(controls)


def fit(training, features, vocabulary, device, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = make_state_model(features, CELL_SET, len(vocabulary), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    examples = [case for case in training if constituents(case[0])]
    targets = [target.value[0] for _, target in examples]
    controls = examples[0][0].observations[0].values
    conditions = torch.from_numpy(np.stack([condition_vector(req, vocabulary) for req, _ in examples])).to(device)
    losses = []

    def sample(values):
        return values[rng.choice(len(values), CELL_SET, replace=len(values) < CELL_SET)]

    for _ in range(STEPS):
        indices = rng.integers(len(examples), size=BATCH)
        observed = torch.from_numpy(np.stack([sample(controls) for _ in indices])).to(device)
        measured = torch.from_numpy(np.stack([sample(targets[index]) for index in indices])).to(device)
        predicted = transform(model, observed, conditions[indices])
        loss = model._compute_distribution_loss(predicted, measured).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite State distribution loss on O08")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), losses


def forecast(model, request, vocabulary, device):
    controls = request.observations[0].values
    if len(controls) % CELL_SET:
        raise ValueError("The frozen O08 query must provide complete State cell sets")
    cells = torch.as_tensor(controls, device=device).reshape(-1, CELL_SET, controls.shape[1])
    condition = torch.as_tensor(condition_vector(request, vocabulary), device=device).expand(len(cells), -1)
    with torch.inference_mode():
        sample = transform(model, cells, condition).reshape(controls.shape).cpu().numpy()
    if not np.isfinite(sample).all():
        raise ValueError("Nonfinite State forecast on O08")
    return sample


def evaluate(data, manifest, model, vocabulary, mean, device):
    def outcomes(partition):
        return {"+".join(constituents(req)): (truth.value[0], forecast(model, req, vocabulary, device))
                for req, truth in data.examples(manifest, "B", VARIANT, partition)}

    query = outcomes("test")
    points = {METHOD: [], "mean": []}
    residuals = []
    for budget in BUDGETS:
        if budget:
            support = outcomes(f"support-{budget}")
            if support.keys() != query.keys():
                raise ValueError("O08 revealed support arms differ from the query panel")
            residuals.append({arm: (truth - estimate).mean(axis=0) for arm, (truth, estimate) in support.items()})
        scores = {METHOD: {}, "mean": {}}
        for arm, (truth, estimate) in query.items():
            residual = np.mean([row[arm] for row in residuals], axis=0) if residuals else 0
            scores[METHOD][arm] = population_distance(truth, estimate + residual)
            scores["mean"][arm] = population_distance(truth, np.broadcast_to(mean, truth.shape))
        for method, arms in scores.items():
            points[method].append({"budget": budget, "energy_distance": float(np.mean(list(arms.values()))),
                                   "energy_distance_by_arm": arms})
    return {method: {"budgets": curve, "budget_auc": budget_auc(
        [(p["budget"], p["energy_distance"]) for p in curve], max_budget=BUDGETS[-1])}
            for method, curve in points.items()}


def run(inputs, output):
    device, lock = runtime()
    benchmark = inputs / "run-spec.json"
    frozen = read_document(benchmark)
    if (frozen["source"], frozen["task"], frozen["variant"], tuple(frozen["budget_levels_per_combination"])) != (
            "O08", "B", VARIANT, BUDGETS):
        raise ValueError("State requires the frozen O08 combination protocol")
    files = ("o08_state.py", "o08_adapter.py", "o10_benchmark.py", "population_state.py")
    descriptors = {fold: inputs / f"dataset-fold-{fold}.json" for fold in frozen["folds"]}
    setup = {"method": METHOD, "upstream_revision": STATE_REVISION, "benchmark_sha256": file_sha256(benchmark),
             "fold_descriptor_sha256": {fold: file_sha256(path) for fold, path in descriptors.items()},
             "source_code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in files},
             "condition": "multi-hot known compound constituents", "cell_set": CELL_SET,
             "width": WIDTH, "layers": LAYERS, "steps": STEPS, "batch_size": BATCH,
             "optimizer": "AdamW", "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
             "loss": "State distribution loss on independently sampled DMSO cells and measured treatment wells",
             "support_update": "equal-weight arm-specific mean residual over revealed support wells", "seed": SEED}
    write_json(output / "fit-spec.json", setup, freeze=True)
    write_json(output / "runtime-lock.json", lock, freeze=True)
    data = adapter()
    folds = {}
    for fold, manifest in descriptors.items():
        pointer, _, _, detail = data.load_fold(manifest)
        training = list(data.examples(manifest, "B", VARIANT, "train"))
        training_arms = {"+".join(constituents(req)) for req, _ in training}
        if training_arms & set(detail["all_heldout_combinations"]):
            raise ValueError("O08 held-out drug combinations appear in State training")
        names = sorted({name for req, _ in training for name in constituents(req)})
        vocabulary = {name: i for i, name in enumerate(names)}
        model, losses = fit(training, len(detail["features"]), vocabulary, device, SEED + int(fold))
        base = data.load_arrays(manifest, pointer, "fit")["training_mean"]
        scores = evaluate(data, manifest, model, vocabulary, base, device)
        if set(scores[METHOD]["budgets"][0]["energy_distance_by_arm"]) != set(detail["scored_two_seen_combinations"]):
            raise ValueError("State did not cover the complete frozen O08 query panel")
        write_json(output / f"{METHOD}.fold-{fold}.metrics.json", {"fold": int(fold),
                   "training_losses": losses, "training_wells": len(training),
                   "query_arms": detail["scored_two_seen_combinations"], "scores": scores})
        checkpoint = output / f"{METHOD}.fold-{fold}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"method": METHOD, "fold": int(fold), "state_dict": model.cpu().state_dict(),
                    "constituent_codes": vocabulary, "feature_ids": detail["features"]}, temporary)
        temporary.replace(checkpoint)
        folds[fold] = {method: result["budget_auc"] for method, result in scores.items()}
        print("O08", METHOD, "fold", fold, folds[fold], flush=True)
    write_json(output / "summary.json", {"source": "O08", "task": "B", "method": METHOD,
                                        "variant": VARIANT, "folds": folds})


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
