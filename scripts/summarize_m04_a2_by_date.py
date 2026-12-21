"""Summarize paired M04 forecast errors by held-out acquisition date."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, median, stdev

from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.m04_benchmark import case_metadata, checked_preparation
from biowm.o02_benchmark import file_sha256


RUNS = {"B09": "B09-h100", "B10": "B10-h100", "B11": "B11-elapsed-h100", "B13": "B13-h100"}
TOLERANCE = 1e-12


def aligned_replay(first, replay, name):
    path = first / name
    if path.read_bytes() != (replay / name).read_bytes():
        raise ValueError(f"M04 independent replay differs in {first.name}/{name}")
    return read_document(path)


def summarize(values):
    return {"mean": mean(values), "median": median(values), "sample_sd": stdev(values),
            "minimum": min(values), "maximum": max(values), "dates_with_lower_model_error": sum(x > 0 for x in values),
            "dates": len(values)}


def audit(root):
    protocol, _ = checked_preparation(root / "dataset.json")
    protocol_hash = file_sha256(root / "run-spec.json")
    fold_ids = sorted(protocol["folds"])
    fold_by_date = {}
    canonical = {}
    by_method = {}
    for method, run in RUNS.items():
        first, replay = root / run, root / (run + "-replay")
        fit = aligned_replay(first, replay, "fit-spec.json")
        runtime = aligned_replay(first, replay, "runtime-lock.json")
        summary = aligned_replay(first, replay, "summary.json")
        if (fit["benchmark_sha256"] != protocol_hash or fit["method"] != method
                or runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]
                or (summary["source"], summary["task"], summary["method"], set(summary["folds"])) !=
                ("M04", "A2", method, set(fold_ids))):
            raise ValueError(f"M04 {method} differs from the accepted H100 protocol")
        by_fold, by_date, max_ref_delta = {}, {}, 0.0
        for fold in fold_ids:
            name = f"{method}.fold-{fold}.metrics.json"
            metrics = aligned_replay(first, replay, name)
            expected = {target["key"]: (well, origin["minute"], target["minute"],
                        min(fit["maximum_truth_cells_per_query"], target["valid"]))
                        for well, origin, target in case_metadata(protocol, fold, "test")}
            cases = metrics["scored_queries"]
            scores = metrics["energy_distance"]
            if set(cases) != set(expected) or scores != summary["folds"][fold]:
                raise ValueError(f"M04 {method} fold {fold} does not match its frozen query population")
            ref_by_case = {key: row["scores"]["persistence"] for key, row in cases.items()}
            sampling = (fit["seed"], fit["predicted_cells"], fit["maximum_truth_cells_per_query"], metrics["scale"])
            original_sampling, original_refs = canonical.setdefault(fold, (sampling, ref_by_case))
            ref_delta = max(abs(original_refs[key] - value) for key, value in ref_by_case.items())
            if sampling != original_sampling or ref_delta > TOLERANCE:
                raise ValueError(f"M04 reference sampling differs across models in fold {fold}")
            max_ref_delta = max(max_ref_delta, ref_delta)
            wells = defaultdict(list)
            for key, row in cases.items():
                if tuple(row[field] for field in ("well", "origin_minute", "target_minute", "scored_rows")) != expected[key]:
                    raise ValueError(f"M04 {method} scored a different target in {key}")
                wells[row["well"]].append(row["scores"]["persistence"] - row["scores"][method])
            dates = defaultdict(list)
            train_dates = {protocol["wells"][well]["date"] for well, role in protocol["folds"][fold].items()
                           if role == "train"}
            for well, improvements in wells.items():
                day = protocol["wells"][well]["date"]
                if day in train_dates or fold_by_date.setdefault(day, fold) != fold:
                    raise ValueError(f"M04 acquisition date {day} crosses holdouts")
                dates[day].append(mean(improvements))
            daily = {day: mean(improvements) for day, improvements in sorted(dates.items())}
            day_summary = summarize(list(daily.values()))
            if not isclose(day_summary["mean"], scores["persistence"] - scores[method], rel_tol=0, abs_tol=TOLERANCE):
                raise ValueError(f"M04 date aggregation does not reproduce fold {fold}")
            by_date.update(daily)
            by_fold[fold] = {"dates": day_summary, "wells": len(wells), "queries": len(cases),
                             "model_energy": scores[method], "persistence_energy": scores["persistence"],
                             "metrics_sha256": file_sha256(first / name)}
        if set(by_date) != set(fold_by_date):
            raise ValueError(f"M04 {method} did not score every common test date")
        by_method[method] = {"by_fold": by_fold, "equal_date_weight": summarize(list(by_date.values())),
                             "paired_improvement_by_date": by_date, "max_reference_delta": max_ref_delta}
    return {"source": "M04", "task": "A2", "variant": protocol["variant"], "run_spec_sha256": protocol_hash,
            "status": "independently_replayed_date_summary", "acquisition_split_by_date": fold_by_date,
            "paired_improvement": "Persistence energy distance minus model energy distance on the same query.",
            "averaging": "Queries equally within a well, wells equally within a date, then dates equally.",
            "interpretation": "Descriptive variation over held-out dates. Dates in one fold share fitted weights.",
            "methods": by_method}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.run.resolve()), freeze=True)


if __name__ == "__main__":
    main()
