"""Group-level uncertainty, conditional on the fitted predictors in the archive."""
import csv
from math import isclose
from statistics import mean, median, stdev

import numpy as np

from .common import OUT, groups, read

SEED = 20261208
RESAMPLES = 20_000


def write_tsv(name, rows):
    path = OUT / (name + ".tsv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def summarize_setting(rows):
    """All differences are drawn from complete pairs, with one vote per group."""
    first = rows[0]
    meta = ("id", "source", "task", "code", "model", "setting", "series", "added_control")
    result = {k: first[k] for k in meta}
    if any(any(row[k] != result[k] for k in meta) for row in rows):
        raise ValueError("Mixed settings in " + first["id"])
    n = len(rows)
    if n != len({r["group"] for r in rows}):
        raise ValueError("Repeated group in " + first["id"])
    result["n"] = n
    values = {name: [float(r[key]) for r in rows] for name, key in
              (("model", "original_model"), ("original", "original_reference"), ("added", "added_score"))}
    for name in ("original", "added"):
        diff = [a - b for a, b in zip(values[name], values["model"])]
        values[name + "_minus_model"] = diff
        result["model_wins_vs_" + name] = sum(d > 0 for d in diff)
        result[name + "_wins_vs_model"] = sum(d < 0 for d in diff)
    for key, arr in values.items():
        result[key + "_mean"] = mean(arr)
        result[key + "_sd"] = stdev(arr) if n > 1 else ""
    return result


def interval(name, unit, scale, values, stat="mean"):
    """Resample whole paired units. The statistic is recomputed in each draw."""
    arr = np.asarray(values, dtype=float)
    f = {"mean": np.mean, "median": np.median}[stat]
    draws = np.random.default_rng(SEED).choice(arr, (RESAMPLES, len(arr)))
    lo, hi = np.quantile(f(draws, axis=1), [.025, .975])
    return dict(contrast=name, unit=unit, scale=scale, n=len(arr), statistic=stat,
                estimate=f(arr), ci_low=lo, ci_high=hi, resamples=RESAMPLES, seed=SEED)


def contrasts(pairs):
    by_source = read(OUT / "by_source.csv")
    history = []
    for r in by_source:
        if r["task"] == "A1":
            data = read(OUT / ("forecast_" + r["source"] + ".csv"))
            latest, full = [mean(float(x[key]) for x in data) for key in ("latest", "ridge")]
            history.append(100 * (1 - full / latest))
    ratios = [1 + float(r["median_relative"]) for r in by_source if r["task"] == "B"]
    assert len(history) == 13 and sum(v > 0 for v in history) == 12 and len(ratios) == 6
    yield interval("TRACE_latest_to_full", "source", "percent_reduction", history, "median")
    yield interval("TRANSFER_model_over_shifted", "source", "AUC_ratio", ratios, "median")
    atlas = read("docs/report-figures/atlas_fold_source_data.tsv", "\t")
    for rid in ("F235", "F236"):
        pre = {r["unit"]: float(r["model"]) for r in atlas if r["id"] == rid and r["series"] == "校正前"}
        rows = pairs[rid,]
        assert len(pre) == len(rows) == 14
        yield interval("FEEDBACK_frozen_minus_corrected_" + rows[0]["model"], "plate", "AUC",
                       [pre[r["group"]] - float(r["original_model"]) for r in rows])
    for rid in ("F237", "F238"):
        rows = pairs[rid,]
        assert len(rows) == 14
        yield interval("SELECT_random_minus_coverage_" + rows[0]["model"], "plate", "energy_distance",
                       [float(r["original_reference"]) - float(r["original_model"]) for r in rows])
    timing = [r for r in read(OUT / "timing_folds.csv") if r["source"] == "S02"]
    direct = {r["fold"]: float(r["hit"]) for r in timing if r["policy"] == "schedule"}
    for key, label in (("B03", "GRU"), ("B06", "LatentODE")):
        gap = [100 * (direct[r["fold"]] - float(r["hit"])) for r in timing if r["policy"] == key]
        assert len(gap) == len(direct) == 5
        yield interval("S02_direct_minus_" + label, "replicate", "percentage_points", gap)


def main():
    pairs = groups(read(OUT / "paired_groups.csv"), "id")
    rows = []
    for ref in read(OUT / "comparisons.csv"):
        s = summarize_setting(pairs[ref["id"],])
        assert s["n"] == int(ref["n"]) and s["added_wins_vs_model"] == int(ref["groups_favor_added"])
        for col, key in (("model", "original_model"), ("original", "original_reference"), ("added", "added_score")):
            assert isclose(s[col + "_mean"], float(ref[key]), abs_tol=1e-12)
        rows.append(s)
    assert len(rows) == len(pairs) == 238 and sum(r["n"] for r in rows) == 967
    assert {r["id"] for r in rows if r["n"] == 1} == {"F221", "F224"}
    ci = list(contrasts(pairs))
    write_tsv("paired_statistics", rows)
    write_tsv("paired_intervals", ci)
    print("238 settings, 967 paired groups, 236 sample SDs per score, 8 paired intervals")


if __name__ == "__main__":
    main()
