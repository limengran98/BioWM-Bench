"""Verify independent runs of the two forecast-information comparisons and export fold results."""

import argparse
from math import isclose
from pathlib import Path
from statistics import mean

from biowm.bergen_benchmark import write_json
from biowm.evidence import emit_csv, equal_checkpoint, read_document


A1_FOLDS = {"M05": 2, "S02": 5, "S04": 3}
A2_FOLDS = {"O01": (480, 600), "O02": (60, 120)}
A2_METHODS = ("B09", "B10", "B11", "B13")
O04_O06_FOLDS = {"O04": (5760, 7200), "O06": (360, 960)}
O04_O06_METHODS = ("B11", "B13")


def verified_summary(directory, checkpoints=()):
    primary, replay = directory / "primary", directory / "replay"
    for name in ("run-spec.json", "runtime-lock.json", "summary.json"):
        if read_document(primary / name) != read_document(replay / name):
            raise ValueError(f"The independent run differs in {directory / name}")
    if read_document(primary / "runtime-lock.json")["device"] != "cuda":
        raise ValueError(f"Expected CUDA evidence in {directory}")
    for checkpoint in checkpoints:
        if not equal_checkpoint(primary / checkpoint, replay / checkpoint):
            raise ValueError(f"The independent fit differs in {directory / checkpoint}")
    return read_document(primary / "summary.json")


def a1_rows(directory):
    for source, expected in A1_FOLDS.items():
        folds = verified_summary(directory / source, (f"B03.fold-{i}.pt" for i in range(1, expected + 1)))["folds"]
        if set(folds) != set(map(str, range(1, expected + 1))):
            raise ValueError(f"Wrong A1 fold set for {source}")
        for fold in folds.values():
            for arm, score in fold["arms"].items():
                yield {"source_id": source, "fold": fold["fold"], "arm": arm, "nmae": score["nmae"],
                       "peak_time_mae_minutes": score["peak_time_mae_minutes"],
                       "scored_windows": fold["scored_windows"], "scored_peak_trajectories": fold["scored_peak_trajectories"]}


def a2_rows(directory, sources=A2_FOLDS, methods=A2_METHODS):
    references = {}
    for method in methods:
        summary = verified_summary(directory / method)
        if set(summary["sources"]) != set(sources):
            raise ValueError(f"Wrong A2 source set for {method}")
        for source, expected in sources.items():
            folds = summary["sources"][source]
            if set(folds) != set(map(str, expected)):
                raise ValueError(f"Wrong A2 fold set for {source} {method}")
            for fold in folds.values():
                target = fold["target_minute"]
                for lane in ("primary", "replay"):
                    metrics = directory / method / lane / f"{source}.fold-{target}.metrics.json"
                    if read_document(metrics) != fold:
                        raise ValueError(f"Standalone fold scores disagree with the summary in {metrics}")
                for anchor in ("first", "latest"):
                    draws = [row for row in fold["draws"] if row["anchor"] == anchor]
                    key = source, target, anchor
                    paired = [(row["seed"], row["anchor_minute"], row["persistence"]) for row in draws]
                    if len(draws) != 32 or len({row["seed"] for row in draws}) != 32:
                        raise ValueError(f"Wrong shared sampling draws for {key} {method}")
                    if any((seed, minute) != (other_seed, other_minute) or not isclose(value, other_value, abs_tol=1e-12)
                           for (seed, minute, value), (other_seed, other_minute, other_value)
                           in zip(paired, references.setdefault(key, paired), strict=True)):
                        raise ValueError(f"Methods disagree on the matched persistence scores for {key}")
                    yield {"source_id": source, "method": method, "target_minute": target, "anchor": anchor,
                           "anchor_minute": draws[0]["anchor_minute"], "draws": len(draws),
                           "model_energy_distance": mean(row["model"] for row in draws),
                           "persistence_energy_distance": mean(row["persistence"] for row in draws),
                           "draws_won": sum(row["model"] < row["persistence"] for row in draws)}


def verify(root):
    a1, a2 = list(a1_rows(root / "A1")), list(a2_rows(root / "A2"))
    summary = {"status": "h100_replay_verified", "A1": {}, "A2": {}}
    for source in A1_FOLDS:
        rows = [row for row in a1 if row["source_id"] == source]
        summary["A1"][source] = {arm: mean(row["nmae"] for row in rows if row["arm"] == arm)
                                  for arm in sorted({row["arm"] for row in rows})}
    for source in A2_FOLDS:
        summary["A2"][source] = {}
        for method in A2_METHODS:
            summary["A2"][source][method] = {}
            for anchor in ("first", "latest"):
                rows = [row for row in a2 if (row["source_id"], row["method"], row["anchor"]) == (source, method, anchor)]
                summary["A2"][source][method][anchor] = {
                    name: mean(row[name] for row in rows)
                    for name in ("model_energy_distance", "persistence_energy_distance")
                }
    emit_csv(root / "a1-folds.csv", a1)
    emit_csv(root / "a2-folds.csv", a2)
    write_json(root / "verified-summary.json", summary)


def s02_factorial_rows(root, followup):
    expected = range(1, A1_FOLDS["S02"] + 1)
    previous = read_document(root / "A1/S02/primary/summary.json")["folds"]
    current = verified_summary(followup / "A1", (f"B03.fold-{i}.pt" for i in expected))["folds"]
    if set(current) != set(previous) or set(current) != set(map(str, expected)):
        raise ValueError("Expected the original five S02 holdouts")
    for label, old in previous.items():
        new = current[label]
        for key in ("scored_windows", "scored_peak_trajectories", "full_checkpoint_sha256"):
            if old[key] != new[key]:
                raise ValueError(f"S02 fold {label} changed {key}")
        for arm in ("history_and_schedule", "persistence"):
            if new["arms"][arm] != old["arms"][arm]:
                raise ValueError(f"S02 fold {label} changed the shared {arm} result")
        scores = {arm: values["nmae"] for arm, values in (old["arms"] | new["arms"]).items()}
        yield {"fold": int(label), **scores,
               "history_gain_when_schedule_known": scores["last_frame_and_schedule"] - scores["history_and_schedule"],
               "history_gain_when_schedule_hidden": scores["last_frame"] - scores["history"],
               "schedule_gain_with_last_frame": scores["last_frame"] - scores["last_frame_and_schedule"],
               "schedule_gain_with_history": scores["history"] - scores["history_and_schedule"],
               "peak_mae_last_frame_and_schedule_minutes": new["arms"]["last_frame_and_schedule"]["peak_time_mae_minutes"],
               "peak_mae_history_and_schedule_minutes": old["arms"]["history_and_schedule"]["peak_time_mae_minutes"]}


def state_multi_origin_rows(followup):
    checkpoints = (f"{source}.fold-{fold}.pt" for source, folds in A2_FOLDS.items() for fold in folds)
    fitted = verified_summary(followup / "A2", checkpoints)["sources"]
    if set(fitted) != set(A2_FOLDS):
        raise ValueError("Expected the original State sources")
    for source, expected in A2_FOLDS.items():
        folds = fitted[source]
        if set(folds) != set(map(str, expected)):
            raise ValueError(f"Wrong State fold set for {source}")
        for fold in folds.values():
            starts = {pair["origin_minute"] for pair in fold["training_pairs"] if pair["sampled_sets"]}
            if len(starts) < 2:
                raise ValueError(f"Expected more than one fitted start in {source} fold {fold['target_minute']}")
            yield {"source_id": source, "target_minute": fold["target_minute"], "anchor_minute": fold["anchor_minute"],
                   "training_origins": len(starts), "draws": len(fold["draws"]), **fold["mean_energy_distance"]}


def verify_followup(root):
    followup = root / "followup"
    a1, a2 = list(s02_factorial_rows(root, followup)), list(state_multi_origin_rows(followup))
    emit_csv(followup / "a1-s02-factorial-folds.csv", a1)
    emit_csv(followup / "a2-state-folds.csv", a2)
    scores = ("persistence", "state_first_origin_fit", "state_multi_origin_fit")
    write_json(followup / "verified-summary.json", {
        "status": "h100_replay_verified", "A1": {"S02": {
            key: mean(row[key] for row in a1) for key in a1[0] if key != "fold"}},
        "A2": {source: {key: mean(row[key] for row in a2 if row["source_id"] == source) for key in scores}
               for source in A2_FOLDS},
    })


def verify_o04_o06_state(root):
    replay = root / "state-multi-origin"
    checkpoints = (f"{source}.fold-{fold}.pt" for source, folds in O04_O06_FOLDS.items() for fold in folds)
    fitted = verified_summary(replay, checkpoints)
    reference = verified_summary(root / "B13")
    if fitted["method"] != "B13" or set(fitted["sources"]) != set(O04_O06_FOLDS):
        raise ValueError("Expected the O04/O06 State fits")
    expected_origins = {("O04", 5760): 3, ("O04", 7200): 4, ("O06", 360): 1, ("O06", 960): 2}
    results = []
    for source, targets in O04_O06_FOLDS.items():
        folds = fitted["sources"][source]
        if set(folds) != set(map(str, targets)):
            raise ValueError(f"Wrong State holdouts for {source}")
        for target in targets:
            fold = folds[str(target)]
            metrics = f"{source}.fold-{target}.metrics.json"
            if any(read_document(replay / lane / metrics) != fold for lane in ("primary", "replay")):
                raise ValueError(f"State results disagree in {metrics}")
            starts = {pair["origin_minute"] for pair in fold["training_pairs"] if pair["sampled_sets"]}
            old = reference["sources"][source][str(target)]
            expected = [(row["seed"], row["persistence"], row["model"])
                        for row in old["draws"] if row["anchor"] == "latest"]
            actual = [(row["seed"], row["persistence"], row["state_first_origin_fit"]) for row in fold["draws"]]
            if len(starts) != expected_origins[source, target] or len(expected) != 32 or actual != expected:
                raise ValueError(f"State fitting starts or paired draws differ in {metrics}")
            means = {name: mean(row[name] for row in fold["draws"]) for name in fold["mean_energy_distance"]}
            if means != fold["mean_energy_distance"]:
                raise ValueError(f"State fold means differ in {metrics}")
            if len(starts) == 1 and any(row["state_first_origin_fit"] != row["state_multi_origin_fit"]
                                        for row in fold["draws"]):
                raise ValueError(f"Single-origin control is different in {metrics}")
            results.append({"source_id": source, "target_minute": target, "anchor_minute": fold["anchor_minute"],
                            "training_origins": len(starts), "draws": len(actual), **means})
    emit_csv(root / "a2-state-multi-origin-folds.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Completed run containing the A1 and A2 evidence directories")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--followup", action="store_true", help="Verify the fourth S02 arm and multi-origin State fit")
    mode.add_argument("--o04-o06", action="store_true", help="Verify and export the O04/O06 matched-origin replay")
    mode.add_argument("--o04-o06-state", action="store_true", help="Verify and export O04/O06 State training-origin fits")
    args = parser.parse_args()
    if args.followup:
        verify_followup(args.root)
    elif args.o04_o06:
        rows = list(a2_rows(args.root, O04_O06_FOLDS, O04_O06_METHODS))
        emit_csv(args.root / "a2-folds.csv", rows)
    elif args.o04_o06_state:
        verify_o04_o06_state(args.root)
    else:
        verify(args.root)


if __name__ == "__main__":
    main()
