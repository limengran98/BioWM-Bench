"""Summarize observation gains and matched persistence on replayed A4 folds."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose, isfinite, log
from pathlib import Path
from statistics import mean, median, stdev

VIEWS = ("frozen", "updated")
FIELD_COUNTS = ("valid_cells", "scored_windows", "observed_update_windows", "scored_timepoints")
COHORT_KEYS = ("acquisition", "scored_cells", "scored_windows", "observed_update_windows", "windows_without_truth")


def indexed_a4(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] == "A4" and row["execution_status"] == "replayed":
                for evidence in json.loads(row["run_evidence"]):
                    if evidence["replay"]:
                        yield row, evidence


def reveal_key(runs, row, evidence):
    spec = json.loads((runs / evidence["frozen_protocol"]).read_bytes())
    identity = row["source_id"], "A4", evidence["variant"]
    if tuple(spec[k] for k in ("source", "task", "variant")) != identity:
        raise ValueError(f"A4 protocol identity differs for {evidence['run']}")
    split_digest = sha256(json.dumps(spec["splits"], sort_keys=True).encode()).hexdigest()
    return (*identity, spec["conversion"], spec["reveal_minutes"], spec["baseline_protocol_sha256"], split_digest)


def load_folds(runs, evidence):
    folds = {}
    for relative in evidence["metrics"]:
        file = runs / relative
        contents = file.read_bytes()
        if contents != (runs / evidence["replay"] / file.name).read_bytes():
            raise ValueError(f"A4 replay disagrees with {file}")
        row = json.loads(contents)
        fold = row["fold"]
        if not isinstance(fold, int) or fold in folds or not file.name.endswith(f"fold-{fold}.metrics.json"):
            raise ValueError(f"Invalid A4 fold in {file}")
        folds[fold] = row
    if len(folds) != evidence["folds"] or len(folds) < 2:
        raise ValueError(f"A4 comparison needs all replayed folds in {evidence['run']}")
    return folds


def validate_scores(scores):
    before, after = (scores[view] for view in VIEWS)
    if not all(isfinite(value) and value >= 0 for value in (before, after)):
        raise ValueError("A4 needs finite nonnegative nMAE in both views")
    if not isclose(scores["update_gain"], before - after, rel_tol=0, abs_tol=1e-12):
        raise ValueError("A4 update gain disagrees with the two view scores")


def paired_scores(model, persistence):
    validate_scores(model)
    validate_scores(persistence)
    margins = {view: persistence[view] - model[view] for view in VIEWS}
    return {"model_nmae": {view: model[view] for view in VIEWS},
            "persistence_nmae": {view: persistence[view] for view in VIEWS}, "persistence_minus_model_nmae": margins,
            "model_gain_minus_persistence_gain": margins["updated"] - margins["frozen"]}


def paired_fold(method, model, reference):
    persistence = reference["scores"].get("persistence", reference["scores"])
    co_scored = model["scores"]["persistence"]
    if (not all(isclose(co_scored[view], persistence[view], rel_tol=0, abs_tol=1e-12) for view in VIEWS)
            or any(model.get(key) != reference.get(key) for key in COHORT_KEYS)):
        raise ValueError("A4 persistence or scoring cohort differs from the indexed reference")
    fields = model.get("fields", {})
    ref_fields = reference.get("fields", {})
    if fields.keys() != ref_fields.keys():
        raise ValueError("A4 scoring fields differ from the indexed reference")
    for field, value in fields.items():
        ref = ref_fields[field]
        if (value["scores"]["persistence"] != ref["scores"]
                or any(value[key] != ref[key] for key in FIELD_COUNTS)):
            raise ValueError(f"A4 persistence or counts disagree for field {field}")

    scores = model["scores"].get(method, model["scores"].get("model"))
    pair = {"unit": model.get("acquisition", f"replicate-{model['fold']}"), "scored_windows": model["scored_windows"],
            **paired_scores(scores, persistence)}
    acquisitions, ref_acquisitions = (row.get("acquisition_scores", {}) for row in (model, reference))
    if acquisitions.keys() != ref_acquisitions.keys():
        raise ValueError("A4 acquisition dates differ from the indexed reference")
    if acquisitions:
        comparisons = {}
        for name, value in acquisitions.items():
            ref = ref_acquisitions[name]
            comparator = ref["scores"].get("persistence", ref["scores"])
            if (value["scores"]["persistence"] != comparator
                    or any(value.get(key) != ref.get(key) for key in COHORT_KEYS)):
                raise ValueError(f"A4 persistence or counts disagree for acquisition {name}")
            comparisons[name] = {"scored_windows": value["scored_windows"],
                                 **paired_scores(value["scores"][method], comparator)}
        if sum(row["scored_windows"] for row in comparisons.values()) != pair["scored_windows"]:
            raise ValueError("A4 acquisition windows do not sum to the fold")
        pair["acquisitions"] = comparisons
    return pair


def paired_summary(folds, *, count_key="positive_folds"):
    def describe(values):
        values = list(values)
        return {"mean": mean(values), "sample_sd": stdev(values), count_key: sum(value > 0 for value in values)}

    margins = {view: describe(row["persistence_minus_model_nmae"][view] for row in folds.values()) for view in VIEWS}
    return {"persistence_minus_model_nmae": margins,
            "model_gain_minus_persistence_gain": describe(row["model_gain_minus_persistence_gain"] for row in folds.values())}


def common_methods(results):
    by_source = defaultdict(lambda: defaultdict(list))
    for row in results:
        by_source[row["source"]][row["method"]].append(row)
    if not by_source:
        return {}
    shared = set.intersection(*(set(method for method, rows in methods.items() if len(rows) == 1)
                                for methods in by_source.values()))
    common = {}
    for method in sorted(shared):
        sources = {}
        for source, methods in sorted(by_source.items()):
            row, = methods[method]
            pairs = row["folds"].values()
            ratios = {}
            for view in VIEWS:
                model = mean(pair["model_nmae"][view] for pair in pairs)
                persistence = mean(pair["persistence_nmae"][view] for pair in pairs)
                ratios[view] = model / persistence if persistence > 0 else None
            sources[source] = {"variant": row["variant"], "fold_count": len(pairs), "error_ratio": ratios,
                               **row["summary"]}
        views = {}
        for view in VIEWS:
            ratios = [row["error_ratio"][view] for row in sources.values() if row["error_ratio"][view] is not None]
            views[view] = {"model_wins": sum(row["persistence_minus_model_nmae"][view]["mean"] > 0 for row in sources.values()),
                           "median_error_ratio": median(ratios) if ratios else None, "sources_with_defined_ratio": len(ratios)}
        common[method] = {"sources": sources, "views": views}
    return common


def summarize_source_scope(sources):
    shifts = {source: values["median_paired_log_ratio_shift"] for source, values in sources.items()}
    return {
        "source_count": len(sources),
        "median_error_ratio_across_sources": {
            view: median(values["median_error_ratio"][view] for values in sources.values()) for view in VIEWS
        },
        "ratio_below_one_sources": {
            view: [source for source, values in sources.items() if values["median_error_ratio"][view] < 1]
            for view in VIEWS
        },
        "median_paired_log_ratio_shift": median(shifts.values()),
        "negative_paired_shift_sources": [source for source, shift in shifts.items() if shift < 0],
        "leave_one_source_out_median_log_shift": {
            omitted: median(shift for source, shift in shifts.items() if source != omitted)
            for omitted in shifts if len(shifts) > 1
        },
    }


def source_sensitivity(summary):
    shared = summary["common_methods"]
    if not shared:
        raise ValueError("A4 source sensitivity needs at least one method with a unique protocol in every source")
    by_source = defaultdict(dict)
    for method, values in shared.items():
        for source, comparison in values["sources"].items():
            by_source[source][method] = comparison["error_ratio"]

    protocols = defaultdict(set)
    for row in summary["comparisons"]:
        if row["method"] in shared:
            protocols[row["source"]].add((row["variant"], row["reference_run"]))

    sources = {}
    for source, methods in sorted(by_source.items()):
        if len(protocols[source]) != 1:
            raise ValueError(f"A4 common methods use different reference cohorts for {source}")
        (variant, reference_run), = protocols[source]
        ratios = list(methods.values())
        if any(value is None or not isfinite(value) or value <= 0 for pair in ratios for value in pair.values()):
            raise ValueError(f"A4 logarithmic sensitivity needs positive, defined error ratios for {source}")
        sources[source] = {
            "variant": variant,
            "reference_run": reference_run,
            "median_error_ratio": {view: median(pair[view] for pair in ratios) for view in VIEWS},
            "median_paired_log_ratio_shift": median(log(pair["updated"]) - log(pair["frozen"]) for pair in ratios),
        }
    one_frame = {source: values for source, values in sources.items()
                 if values["variant"].endswith("_origin_frame_reveal")}
    return {
        "all_sources": summarize_source_scope(sources),
        "origin_frame_only": summarize_source_scope(one_frame) if one_frame else None,
        "by_source": sources,
        "common_methods": sorted(shared),
        "index_sha256": summary["index_sha256"],
        "metric": summary["metric"],
        "task": summary["task"],
    }


def summarize(runs, index):
    references = {}
    for row, evidence in indexed_a4(index / "simple-references.csv"):
        if row["method_id"] != "persistence":
            continue
        key = reveal_key(runs, row, evidence)
        if key in references:
            raise ValueError(f"Multiple replayed persistence references for {key}")
        references[key] = (evidence["run"], load_folds(runs, evidence))

    results = []
    for row, evidence in indexed_a4(index / "data-task-method.csv"):
        source, method, variant = row["source_id"], row["method_id"], evidence["variant"]
        name, reference = references[reveal_key(runs, row, evidence)]
        measured = load_folds(runs, evidence)
        if measured.keys() != reference.keys():
            raise ValueError(f"A4 holdout folds differ for {evidence['run']}")
        paired = {fold: paired_fold(method, model, reference[fold]) for fold, model in sorted(measured.items())}
        if len({fold["unit"] for fold in paired.values()}) != len(paired):
            raise ValueError(f"A4 independent holdout units repeat for {evidence['run']}")
        result = {"source": source, "method": method, "variant": variant, "run": evidence["run"],
                  "replay": evidence["replay"], "reference_run": name, "folds": paired, "summary": paired_summary(paired)}
        acquisitions = [(name, record) for fold in paired.values() for name, record in fold.get("acquisitions", {}).items()]
        if acquisitions:
            if len(dict(acquisitions)) != len(acquisitions) or any("acquisitions" not in fold for fold in paired.values()):
                raise ValueError(f"A4 dates must partition the held-out acquisitions for {evidence['run']}")
            result["acquisition_summary"] = {"count": len(acquisitions),
                                             **paired_summary(dict(acquisitions), count_key="positive_acquisitions")}
        results.append(result)

    return {"task": "A4", "metric": "nMAE", "source_count": len({row["source"] for row in results}),
            "replayed_comparisons": len(results), "comparisons": results, "common_methods": common_methods(results),
            "index_sha256": {name: sha256((index / name).read_bytes()).hexdigest()
                             for name in ("data-task-method.csv", "simple-references.csv")},
            "scope": "Report fold-level paired differences within each source and reveal protocol. "
                     "A positive margin means lower model error. Extra gain is the change in that margin after revelation. "
                     "Folds are disjoint held-out groups. A fold can contain multiple acquisitions, and methods share cohorts. "
                     "The common-method summary gives one vote to each source with a unique replayed protocol for that method. "
                     "Reveal durations and the measured signals are source-specific."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path("docs/benchmark-index"))
    parser.add_argument("--source-sensitivity", action="store_true",
                        help="Report equal-source summaries and leave-one-source-out sensitivity for common methods.")
    args = parser.parse_args()
    result = summarize(args.runs, args.index)
    if args.source_sensitivity:
        result = source_sensitivity(result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
