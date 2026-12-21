"""Evaluate elapsed-time CPA on the frozen O03 replicate and time holdouts."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .bergen_benchmark import write_json
from .o02_benchmark import SEED, file_sha256
from .o03_benchmark import CONTEXT, HOURS, SOURCE, VARIANT, adapter, checked_fold
from .o03_flows import score
from .o03_state import SCORED_CELLS
from .population_cpa import METHOD, fit_snapshots, parameters, predict, runtime


REFERENCES = ("mean", "persistence")


def run(inputs, output):
    device, lock = runtime()
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "fit-spec.json", {"method": METHOD, **parameters(),
               "benchmark_sha256": file_sha256(inputs / "run-spec.json"),
               "source_code_sha256": {name: file_sha256(Path(__file__).with_name(name))
                                      for name in ("o03_cpa.py", "o03_flows.py", "o03_benchmark.py")},
               "fit_interval_hours": HOURS[1] - HOURS[0], "query_interval_hours": HOURS[2] - HOURS[0],
               "input": "measured expression and elapsed hours; guides define evaluation groups",
               "inner_validation": "one fifth of each measured training guide/time population",
               "scored_cell_budget": SCORED_CELLS, "seed": SEED}, freeze=True)
    data = adapter()
    folds = {}
    for fold in (1, 2):
        manifest = inputs / f"fold-{fold}.json"
        spec, _, index, split = checked_fold(manifest)
        if (index, spec["origin_hour"], spec["fit_target_hour"], spec["query_target_hour"]) != (fold, *HOURS):
            raise ValueError("O03 requires the frozen three-time-point clock")
        rng = np.random.default_rng(SEED + fold)
        cases = list(data.examples(manifest, "A2", VARIANT, "train"))
        snapshots, guide_means = [], {}
        for request, truth in cases:
            guide = request.background[CONTEXT]
            measured = truth.value[0]
            guide_means[guide] = measured.mean(axis=0)
            for cells, hours in ((request.observations[0].values, 0.0), (measured, truth.targets_at[0] - request.origin)):
                validation = np.zeros(len(cells), dtype=bool)
                validation[rng.permutation(len(cells))[:len(cells) // 5]] = True
                snapshots.append((cells, hours, validation))
        if guide_means.keys() != set(spec["groups"]) or len(cases) != len(guide_means):
            raise ValueError("O03 training guide panel differs from the frozen split")
        model, losses = fit_snapshots(snapshots, split["selected_gene_ids"], device, SEED + fold)
        query = data.examples(manifest, "A2", VARIANT, "test")
        scores, samples = score(METHOD, lambda initial, hours: predict(model, initial, hours, device),
                                query, guide_means, SEED + fold)
        folds[fold] = {method: mean(row["energy_distance"][method] for row in scores.values())
                       for method in (METHOD, *REFERENCES)}
        write_json(output / f"{METHOD}.fold-{fold}.metrics.json", {"fold": fold, "energy_distance": folds[fold],
                   "fit_replicate": split["fit_replicate"], "query_replicate": split["query_replicate"],
                   "training_losses": losses, "per_guide_target": scores})
        checkpoint = output / f"{METHOD}.fold-{fold}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": model.cpu().state_dict(), "predictions": samples, "fold": fold,
                    "selected_gene_ids": split["selected_gene_ids"], "groups": spec["groups"]}, temporary)
        temporary.replace(checkpoint)
        print(SOURCE, METHOD, fold, len(scores), folds[fold], flush=True)
    write_json(output / "summary.json", {"source": SOURCE, "task": "A2", "method": METHOD,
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
