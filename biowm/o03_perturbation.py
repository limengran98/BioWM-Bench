"""Freeze unseen-guide population queries and one-support adaptation for O03."""

import argparse
import fcntl
from functools import lru_cache
from pathlib import Path
import tarfile

import numpy as np

from .bergen_benchmark import write_json
from .evidence import read_document
from .interfaces import (Action, ContextValue, DataCard, ObservationBlock, ObservedTarget, SourceCounts,
                         SplitMember, TaskCard, build_prediction_request, validate_splits)
from .o02_benchmark import Population, file_sha256, rank_genes, write_array
from .o03_benchmark import (ARCHIVE, GUIDES, LIBRARIES, LICENSE, ORIGIN, SOURCE, VERSION, guide_reference,
                            read_library, released_files)
from .o07_benchmark import CONTROL, EVAL_CELLS_PER_TARGET_POOL, SEED, TRAIN_CELLS_PER_TARGET
from .o07_gears import load_arrays


CONVERSION = "o03-untargeted-b-v1"
VARIANT = "unseen_guide_at_later_time"
MEASUREMENT = "matched_nontargeting_expression"
NON_TARGETING = "Non-Targeting"
SAFE_CUTTER = "Safe_Cutter"
FIT_HOUR, QUERY_HOUR = 12, 18
BUDGETS = (0, 1)
PARTITIONS = {"train": "fit", "support-1": "support-1", "test": "query"}


def split_libraries(fit_repeat):
    test_repeat = 3 - fit_repeat
    assignments = {"fit": (FIT_HOUR, fit_repeat), "support-1": (QUERY_HOUR, fit_repeat),
                   "query": (QUERY_HOUR, test_repeat)}
    members = [SplitMember(LIBRARIES[key][1], role, {"library": LIBRARIES[key][1], "replicate": str(key[1])})
               for role, key in assignments.items()]
    validate_splits(members, ("library",))
    validate_splits([member for member in members if member.partition != "fit"], ("replicate",))
    return assignments


def choose(rng, indices, count):
    return np.sort(rng.choice(indices, count, replace=False))


def fit_coordinates(library, targets, rng):
    allowed = np.isin(library.targets, (*targets, NON_TARGETING))
    population = library.population
    eligible = population.expression[allowed]
    selected = rank_genes([Population(np.flatnonzero(allowed), population.genes, eligible, 0)])
    controls = np.flatnonzero(library.targets == NON_TARGETING)
    outcomes = [choose(rng, np.flatnonzero(library.targets == gene), TRAIN_CELLS_PER_TARGET) for gene in targets]
    observed_controls = choose(rng, controls, TRAIN_CELLS_PER_TARGET)
    indices = np.concatenate([*outcomes, observed_controls])
    matching_pool = np.setdiff1d(controls, observed_controls)
    matched = rng.choice(matching_pool, len(indices), replace=len(matching_pool) < len(indices))
    expression = population.expression
    labels = np.where(library.targets[indices] == NON_TARGETING, CONTROL, library.targets[indices])
    arrays = {"expression": expression[indices][:, selected].toarray(), "targets": labels,
              "controls": expression[matched][:, selected].toarray(),
              "training_mean": np.asarray(eligible[:, selected].mean(axis=0)).ravel()}
    return selected, arrays, indices, matched


def evaluation_coordinates(library, heldout, selected, rng):
    rows = [choose(rng, np.flatnonzero(library.targets == target), EVAL_CELLS_PER_TARGET_POOL) for target in heldout]
    indices = np.concatenate(rows)
    controls = np.flatnonzero(library.targets == NON_TARGETING)
    matched = rng.choice(controls, len(indices), replace=len(controls) < len(indices))
    expression = library.population.expression
    return ({"controls": expression[matched][:, selected].toarray(), "targets": library.targets[indices]},
            {"expression": expression[indices][:, selected].toarray()}, indices, matched)


def positions(library, indices, matched):
    cells = library.population.cells
    return {"outcome_barcodes": [cells[i] for i in indices], "control_barcodes": [cells[i] for i in matched]}


def prepare(manifest, output):
    final = output / "run-spec.json"
    if final.exists():
        for fold in range(1, 7):
            _, _, metadata, _ = checked_fold(output / f"fold-{fold}.json")
            for name in metadata["matrices"]:
                checked_array(output, metadata, fold, name)
        return
    files = {entry.local_path.name: entry for entry in released_files(manifest)}
    guides = guide_reference(files[GUIDES].local_path)
    targets = sorted(set(guides.values()) - {NON_TARGETING, SAFE_CUTTER})
    if len(targets) != 23:
        raise ValueError("Expected the full 23-target O03 genetic panel")
    with tarfile.open(files[ARCHIVE].local_path, "r:") as archive:
        libraries = {key: read_library(archive, *names, guides) for key, names in LIBRARIES.items()
                     if key[0] in {FIT_HOUR, QUERY_HOUR}}
    candidate_genes = libraries[(FIT_HOUR, 1)].population.genes
    if any(library.population.genes != candidate_genes for library in libraries.values()):
        raise ValueError("O03 library RNA genes changed order")
    panels = [sorted(group.tolist()) for group in np.array_split(np.random.default_rng(SEED).permutation(targets), 3)]
    folds = {}
    for fit_repeat in (1, 2):
        split = split_libraries(fit_repeat)
        fit_library = libraries[split["fit"]]
        for index, heldout in enumerate(panels, start=1):
            fold = (fit_repeat - 1) * len(panels) + index
            rng = np.random.default_rng(SEED + fold)
            recognized = sorted(set(targets) - set(heldout))
            selected, training, indices, controls = fit_coordinates(fit_library, recognized, rng)
            matrices = {"fit": training}
            trace = {"fit": positions(fit_library, indices, controls)}
            for stage in ("support-1", "query"):
                library = libraries[split[stage]]
                inputs, truth, indices, controls = evaluation_coordinates(library, heldout, selected, rng)
                matrices[f"{stage}-inputs"] = inputs
                matrices[f"{stage}-truth"] = truth
                trace[stage] = positions(library, indices, controls)
            hashes = {}
            for name, data in matrices.items():
                filename = output / f"fold-{fold}.{name}.npz"
                write_array(filename, **data)
                hashes[name] = file_sha256(filename)
            folds[fold] = {"fit_repeat": fit_repeat, "heldout_targets": heldout, "training_targets": sorted([*recognized, CONTROL]),
                           "features": [candidate_genes[i] for i in selected], "matrices": hashes, "cell_rows": trace,
                           "libraries": {role: LIBRARIES[key][1] for role, key in split.items()}}
            write_json(output / f"fold-{fold}.json", {"fold": fold, "acquisition_manifest": str(manifest)}, freeze=True)
    write_json(final, {"source": SOURCE, "task": "B", "variant": VARIANT, "conversion": CONVERSION,
                       "target_type": "population", "track": "controlled", "archives": {k: v.sha256 for k, v in files.items()},
                       "source_code_sha256": file_sha256(Path(__file__)), "targets": targets, "budgets": BUDGETS,
                       "fit_hour": FIT_HOUR, "query_hour": QUERY_HOUR, "fit_pool": "12h source replicate",
                       "support_pool": "18h source replicate, different measured library from fit",
                       "query_pool": "18h independent replicate from support", "baseline_control": NON_TARGETING,
                       "other_published_control": SAFE_CUTTER, "fit_cell_cap_per_group": TRAIN_CELLS_PER_TARGET,
                       "query_cell_cap_per_group": EVAL_CELLS_PER_TARGET_POOL, "point_metric": "energy_distance",
                       "primary_metric": "budget_auc", "feature_filter": "training-only normalized RNA variance",
                       "source_population_counts": {LIBRARIES[k][1]: {"raw": v.raw_cells,
                           "single_guide": len(v.population.cells)} for k, v in libraries.items()}, "folds": folds}, freeze=True)
    print(f"O03 B froze {len(targets)} targets in both replicate directions and three gene splits", flush=True)


@lru_cache(maxsize=6)
def checked_fold(manifest):
    descriptor = read_document(manifest)
    files = released_files(Path(descriptor["acquisition_manifest"]))
    spec = read_document(manifest.parent / "run-spec.json")
    if ((spec["source"], spec["task"], spec["variant"], spec["source_code_sha256"]) !=
            (SOURCE, "B", VARIANT, file_sha256(Path(__file__))) or
            spec["archives"] != {entry.local_path.name: entry.sha256 for entry in files}):
        raise ValueError("O03 B source or conversion changed after the freeze")
    fold = spec["folds"][str(descriptor["fold"])]
    split = split_libraries(fold["fit_repeat"])
    if (fold["libraries"] != {role: LIBRARIES[key][1] for role, key in split.items()}
            or set(fold["heldout_targets"]) & set(fold["training_targets"])):
        raise ValueError("O03 B independent libraries or target holdouts changed")
    return spec, files, fold, descriptor["fold"]


def checked_array(directory, fold, run_fold, role):
    path = directory / f"fold-{run_fold}.{role}.npz"
    if file_sha256(path) != fold["matrices"][role]:
        raise ValueError(f"O03 B input array changed after the freeze: {path.name}")
    return load_arrays(path)


class O03Perturbation:
    def data_card(self, manifest):
        spec, files, _, _ = checked_fold(manifest)
        counts = SourceCounts(independent_experiments=2, conditions=len(spec["targets"]),
                              samples=len(spec["source_population_counts"]), prediction_windows=2 * len(spec["targets"]),
                              task_instances=1)
        return DataCard(SOURCE, ORIGIN, VERSION, CONVERSION, LICENSE, files, counts, "Homo sapiens",
                        {MEASUREMENT: "log1p RNA counts per 10,000 UMI"}, "assay_stage", ("replicate", "library"),
                        "Unpaired same-library control and target cells.", "Guide and matched controls known at zero budget.",
                        "Train at 12h and score held-out targets at measured 18h endpoints.",
                        "Non-targeting cells provide the matched control.", "Only RNA rows with one validated guide are used.",
                        ("B",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("B", VARIANT):
            raise KeyError((task, variant))
        spec, _, fold, _ = checked_fold(manifest)
        return TaskCard(task, variant, CONVERSION, "population", "held_out_target_and_replicate", "budget_auc",
                        {"point_metric": "energy_distance", "support_budgets": spec["budgets"]}, (MEASUREMENT,),
                        ("assay_hour",), ("genetic_target",), tuple(fold["features"]), "assay_stage", (1.0,), (), {},
                        {"support_library": fold["libraries"]["support-1"], "query_library": fold["libraries"]["query"]})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        _, _, fold, index = checked_fold(manifest)
        role = PARTITIONS[partition]
        if role == "fit":
            inputs = checked_array(manifest.parent, fold, index, role)
            truth = inputs["expression"]
        else:
            inputs = checked_array(manifest.parent, fold, index, f"{role}-inputs")
            truth = checked_array(manifest.parent, fold, index, f"{role}-truth")["expression"]
        names = card.target_features
        library = fold["libraries"][role]
        hour = FIT_HOUR if role == "fit" else QUERY_HOUR
        for target in sorted(set(inputs["targets"])):
            mask = inputs["targets"] == target
            key = f"{SOURCE}/{index}/{partition}/{target}"
            observation = ObservationBlock(MEASUREMENT, 0.0, 0.0, inputs["controls"][mask], names)
            actions = () if target == CONTROL else (Action("genetic_target", 0.0, None, str(target), 0.0),)
            request = build_prediction_request(key, "population", 0.0, (1.0,), (observation,), actions,
                                               {"assay_hour": ContextValue(hour, 0.0)}, observation_channels=(MEASUREMENT,),
                                               action_channels=card.action_channels, context_keys=card.context_keys,
                                               target_features=names)
            yield request, ObservedTarget(key, library, "population", (1.0,), names, (truth[mask],))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.manifest.resolve(), args.output.resolve())
