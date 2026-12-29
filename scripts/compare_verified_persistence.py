"""Export paired A1 and A2 scores from independently replayed evidence."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys


METRICS = {"A1": "normalized_mae", "A2": "energy_distance"}
FIELDS = ("task", "source_id", "method_id", "fold", "metric", "method_score",
          "persistence_score", "run", "replay", "reference_run")
SUMMARY_FIELDS = ("task", "source_id", "method_id", "metric", "folds", "folds_won",
                  "method_mean", "persistence_mean", "mean_paired_improvement",
                  "paired_improvement_fold_sample_sd", "run", "replay", "reference_run")


def replayed_runs(index):
    with index.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] in METRICS and row["execution_status"] == "replayed":
                for run in json.loads(row["run_evidence"]):
                    if run["replay"]:
                        yield row, run


def protocol_key(runs, row, evidence):
    content = (runs / evidence["frozen_protocol"]).read_bytes()
    frozen = json.loads(content)
    digest = frozen.get("baseline_protocol_sha256") or hashlib.sha256(content).hexdigest()
    return row["task"], row["source_id"], digest


def fold_score(document, task, method):
    if task == "A2":
        return document["energy_distance"][method]
    for key in ("fold_nmae", "within_replicate_macro_nmae"):
        if key in document:
            return document[key][method]
    if "methods" in document:
        return document["methods"][method]["normalized_mae"]
    return mean(group["score"] for group in document["normalized_mae"].values())


def folds(runs, evidence, task, method):
    result = {}
    for relative in evidence["metrics"]:
        file = runs / relative
        fold = file.name.rsplit("fold-", 1)[1].removesuffix(".metrics.json")
        document = json.loads(file.read_bytes())
        score = fold_score(document, task, method)
        if fold in result or not math.isfinite(score):
            raise ValueError(f"Invalid or duplicate fold in {file}")
        result[fold] = (score, document)
    if len(result) != evidence["folds"] or not result:
        raise ValueError(f"Wrong number of folds in {evidence['run']}")
    return result


def scores(folds_by_label):
    return {label: value for label, (value, _) in folds_by_label.items()}


def check_cohort(primary, reference):
    # Some metric files publish additional identifiers beyond the frozen split.
    exact = ("target_minute", "scored_cells", "scored_wells", "fit_replicate", "query_replicate")
    for key in primary.keys() & reference.keys() & set(exact):
        if primary[key] != reference[key]:
            raise ValueError(f"Paired metric files disagree on {key}")
    for key in ("field_scores", "condition_replicate_scores", "acquisition_scores",
                "normalized_mae", "scored_queries", "per_guide_target"):
        if key in primary and key in reference and primary[key].keys() != reference[key].keys():
            raise ValueError(f"Paired metric files disagree on the scoring units in {key}")


def comparison_rows(runs, index):
    references = {}
    for row, evidence in replayed_runs(index / "simple-references.csv"):
        if row["method_id"] != "persistence":
            continue
        key = protocol_key(runs, row, evidence)
        measured = folds(runs, evidence, row["task"], "persistence")
        if key in references and scores(references[key][0]) != scores(measured):
            raise ValueError(f"Persistence references disagree for {key[:2]}")
        references.setdefault(key, (measured, evidence["run"]))

    for row, evidence in replayed_runs(index / "data-task-method.csv"):
        task, source, method = row["task"], row["source_id"], row["method_id"]
        key = protocol_key(runs, row, evidence)
        measured = folds(runs, evidence, task, method)
        if key not in references:
            raise ValueError(f"No replayed persistence reference matches {evidence['run']}")
        reference, reference_run = references[key]
        if measured.keys() != reference.keys():
            raise ValueError(f"Reference folds differ for {evidence['run']}")
        for fold in sorted(measured, key=int):
            value, document = measured[fold]
            baseline, reference_document = reference[fold]
            check_cohort(document, reference_document)
            co_scored = document.get("energy_distance", {}).get("persistence")
            if co_scored is not None and co_scored != baseline:
                raise ValueError(f"Co-scored persistence differs in {evidence['run']} fold {fold}")
            yield (task, source, method, fold, METRICS[task], value, baseline,
                   evidence["run"], evidence["replay"], reference_run)


def summarize_comparisons(rows):
    groups = {}
    for task, source, method, _, metric, score, persistence, run, replay, reference_run in rows:
        key = (task, source, method, metric, run, replay, reference_run)
        groups.setdefault(key, []).append((score, persistence))

    for key, scores in sorted(groups.items()):
        task, source, method, metric, run, replay, reference_run = key
        method_scores, reference_scores = zip(*scores, strict=True)
        improvements = [reference - score for score, reference in scores]
        yield (task, source, method, metric, len(scores), sum(value > 0 for value in improvements),
               mean(method_scores), mean(reference_scores), mean(improvements),
               stdev(improvements) if len(improvements) > 1 else None, run, replay, reference_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Root of the durable run artifacts")
    parser.add_argument("--index", type=Path, default=Path("docs/benchmark-index"))
    parser.add_argument("--summary", action="store_true", help="Report each model run's paired fold summary")
    options = parser.parse_args()
    rows = sorted(comparison_rows(options.runs, options.index),
                  key=lambda row: (*row[:3], int(row[3]), row[7]))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(SUMMARY_FIELDS if options.summary else FIELDS)
    writer.writerows(summarize_comparisons(rows) if options.summary else rows)


if __name__ == "__main__":
    main()
