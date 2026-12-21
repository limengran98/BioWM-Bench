"""Fit State on the measured six-hour transition and roll it to held-out 18h."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import write_json
from .interfaces import Prediction
from .o02_benchmark import SEED, file_sha256
from .o03_benchmark import CONTEXT, HOURS, SOURCE, VARIANT, adapter, checked_fold
from .o10_benchmark import LAYERS, METHOD, STATE_REVISION, WIDTH, energy, make_state_model
from .population_state import BATCH, CELL_SET, LEARNING_RATE, STEPS, WEIGHT_DECAY, runtime


SCORED_CELLS = 128
MACRO_METHODS = (METHOD, "mean", "persistence")
STEP_HOURS = HOURS[1] - HOURS[0]


def transition(model, measurements, condition):
    expanded = condition[:, None].expand(-1, measurements.shape[1], -1)
    prediction = model({"ctrl_cell_emb": measurements, "pert_emb": expanded})
    return prediction.reshape_as(measurements)


def fit(cases, groups, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    conditions = torch.eye(len(groups), dtype=torch.float32, device=device)
    train = {request.background[CONTEXT]: (request.observations[0].values, target.value[0])
             for request, target in cases}
    if train.keys() != set(groups) or len(train) != len(cases):
        raise ValueError("State requires the complete O03 training guide panel")
    features = len(cases[0][0].target_features)
    model = make_state_model(features, CELL_SET, len(groups), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    losses = []
    for _ in range(STEPS):
        indices = rng.integers(len(groups), size=BATCH)
        pairs = [train[groups[index]] for index in indices]
        initial, measured = (torch.from_numpy(np.stack([values[rng.choice(len(values), CELL_SET, replace=False)]
                                                        for values in populations])).to(device)
                             for populations in zip(*pairs))
        expected = transition(model, initial, conditions[indices])
        loss = model._compute_distribution_loss(expected, measured).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite State loss on O03")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    guide_means = {group: future.mean(axis=0) for group, (_, future) in train.items()}
    return model.eval(), conditions, guide_means, losses


def score(model, conditions, guide_means, test, groups, device, seed):
    rng = np.random.default_rng(seed)
    queries, predictions = {}, {}
    with torch.inference_mode():
        for request, measured in test:
            group = request.background[CONTEXT]
            origin = request.observations[0].values
            count = SCORED_CELLS
            visible = origin[rng.choice(len(origin), count, replace=len(origin) < count)]
            condition = conditions[groups.index(group)].expand(count // CELL_SET, -1)
            observed = measured.value[0]
            truth = observed[rng.choice(len(observed), min(len(observed), count), replace=False)]
            steps, remainder = divmod(request.targets_at[0] - request.origin, STEP_HOURS)
            if remainder or steps != 2:
                raise ValueError("The O03 held-out clock requires exactly two measured-duration transitions")
            estimate = torch.from_numpy(visible).to(device).reshape(-1, CELL_SET, visible.shape[-1])
            for _ in range(int(steps)):
                estimate = transition(model, estimate, condition)
            sample = estimate.reshape(visible.shape).cpu().clone()
            if not torch.isfinite(sample).all():
                raise ValueError(f"Nonfinite O03 prediction for {group}")
            Prediction(request.example_id, "population", request.targets_at, request.target_features,
                       population_samples=(sample.numpy(),)).validate_against(measured)
            metrics = {name: energy(truth, values) for name, values in {METHOD: sample.numpy(),
                       "mean": np.broadcast_to(guide_means[group], visible.shape), "persistence": visible}.items()}
            queries[group] = {"held_out_library": measured.independent_unit_id, "available_input_cells": len(origin),
                              "available_truth_cells": len(observed), "scored_truth_cells": len(truth),
                              "predicted_cells": count, "origin_hour": request.origin,
                              "target_hour": request.targets_at[0], "energy_distance": metrics}
            predictions[group] = sample
    if queries.keys() != set(groups):
        raise ValueError("O03 is missing scored guide groups")
    return queries, predictions


def run(inputs, output):
    device, lock = runtime()
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"method": METHOD, "native_source_revision": STATE_REVISION,
               "benchmark_spec_sha256": file_sha256(inputs / "run-spec.json"), "source_code_sha256": file_sha256(Path(__file__)),
               "hidden_width": WIDTH, "layers": LAYERS, "cell_set": CELL_SET, "batch": BATCH, "steps": STEPS,
               "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "optimizer": "AdamW",
               "condition": "one-hot known guide target, including distinct controls", "step_hours": STEP_HOURS,
               "rollout_steps": 2, "seed": SEED, "scored_cell_budget": SCORED_CELLS,
               "mean_reference": "same guide group's training 12h feature mean"}, freeze=True)
    folds = {}
    dataset = adapter()
    for fold in (1, 2):
        manifest = inputs / f"fold-{fold}.json"
        spec, _, index, split = checked_fold(manifest)
        if (index, spec["origin_hour"], spec["fit_target_hour"], spec["query_target_hour"]) != (fold, *HOURS):
            raise ValueError("O03 differs from the measured train and query time grid")
        seed = SEED + fold
        groups = spec["groups"]
        train = list(dataset.examples(manifest, "A2", VARIANT, "train"))
        model, conditions, means, losses = fit(train, groups, device, seed)
        test = dataset.examples(manifest, "A2", VARIANT, "test")
        queries, predictions = score(model, conditions, means, test, groups, device, seed)
        folds[fold] = {method: mean(row["energy_distance"][method] for row in queries.values()) for method in MACRO_METHODS}
        write_json(output / f"{METHOD}.fold-{fold}.metrics.json", {"fold": fold, "fit_replicate": split["fit_replicate"],
                   "query_replicate": split["query_replicate"], "energy_distance": folds[fold],
                   "training_loss": losses, "per_guide_target": queries})
        checkpoint = output / f"{METHOD}.fold-{fold}.pt"
        pending = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": model.cpu().state_dict(), "predictions": predictions,
                    "selected_gene_ids": split["selected_gene_ids"], "groups": groups, "fold": fold}, pending)
        pending.replace(checkpoint)
        print(SOURCE, METHOD, "fold", fold, len(queries), "held-out predictions", folds[fold], flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "A2", "variant": VARIANT,
                                        "method": METHOD, "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().parent != args.inputs.resolve():
        parser.error("Choose an output subdirectory of the frozen preparation")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.inputs.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
