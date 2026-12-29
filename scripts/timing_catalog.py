"""Task H. Reconstruct peak capture from held-out fields and colony counts."""
from collections import defaultdict
import json
from math import isclose
from pathlib import Path
from statistics import mean

from scripts.catalog_stats import sample_sd
from biowm.catalog import reference_results
from scripts.decision_audit import CODES, ROOT, digest, read, write

LIBRARY = ROOT.parent / "reconstruction"
OUTPUT = Path("biowm/timing_results.json")
# A setting uses one source and trajectory method. Channels share replicates.
DESIGN = {"S02": (("ERK",), 5), "M03": (("Msn2_ratio", "Dot6_ratio"), 3)}
POLICIES = (*CODES, "fixed", "schedule")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hit_rate(source, records):
    """Use equal field weights for S02, equal colony then strain weights for M03."""
    totals = defaultdict(lambda: [0, 0])
    for row in records:
        key = row["field"] if source == "S02" else row["colony"]
        hits, peaks = int(row["hits"]), int(row["peaks"])
        require(0 <= hits <= peaks <= int(row["origins"]), f"Invalid counts in {key}")
        totals[key][0] += hits
        totals[key][1] += peaks
    if source == "S02":
        return mean(hits / peaks for hits, peaks in totals.values())
    strains = defaultdict(list)
    for colony, (hits, peaks) in totals.items():
        if peaks:
            strains[colony.rsplit("/", 1)[0]].append(hits / peaks)
    require(len(strains) == 2, "Missing M03 strain")
    return mean(mean(rates) for rates in strains.values())


def fold_rates():
    checks = json.loads((LIBRARY / "verification.json").read_text())["tables"]
    for name in ("s02_fields.csv", "m03_timing.csv", "timing_folds.csv", "timing_summary.csv"):
        require(digest(LIBRARY / name) == checks[name], f"Wrong input checksum for {name}")
    rates = {}
    for source, filename in (("S02", "s02_fields.csv"), ("M03", "m03_timing.csv")):
        groups = defaultdict(dict)
        channels, n = DESIGN[source]
        for row in read(LIBRARY / filename):
            if row["policy"] not in POLICIES:
                continue
            key = row.get("channel", "ERK"), int(row["fold"]), row["policy"]
            unit = row["field"] if source == "S02" else (row["colony"], row["origin"])
            require(unit not in groups[key], f"Duplicate {source} unit {unit} in {key}")
            groups[key][unit] = row
        for channel in channels:
            for fold in range(1, n + 1):
                def denominators(block):
                    return {key: (r["origins"], r["peaks"], r.get("choices")) for key, r in block.items()}
                matched = denominators(groups[channel, fold, "fixed"])
                for policy in POLICIES:
                    block = groups.pop((channel, fold, policy))
                    require(matched and denominators(block) == matched, "Unmatched timing observations")
                    rates[source, channel, fold, policy] = hit_rate(source, block.values())
        require(not groups, f"Unexpected timing channels or replicates in {source}")
    checked = set()
    for row in read(LIBRARY / "timing_folds.csv"):
        key = row["source"], row["channel"], int(row["fold"]), row["policy"]
        if key in rates:
            require(key not in checked and isclose(rates[key], float(row["hit"]), abs_tol=1e-12),
                    f"Fold mismatch {key}")
            checked.add(key)
    require(checked == set(rates), "Missing timing scores")
    return rates


def build():
    rates = fold_rates()
    base = {(r["source_id"], r["method_id"]): r
            for r in reference_results(task="A1", archive_v1=True)["results"]}
    results, summaries, folds, index = [], [], [], []
    for source, (channels, n) in DESIGN.items():
        # Average channel rates within the held-out replicate before estimating SD.
        scores = {policy: [mean(rates[source, ch, f, policy] for ch in channels)
                           for f in range(1, n + 1)] for policy in POLICIES}
        for code in CODES:
            rid = f"H{len(results)+1:03d}"
            original = base[source, code]
            values = scores[code]
            series = {}
            for ref in ("fixed", "schedule"):
                control = scores[ref]
                delta = [a-b for a, b in zip(values, control, strict=True)]
                series[ref] = dict(test_groups=n, control=ref, model_mean=mean(values),
                                   model_sample_sd=sample_sd(values), control_mean=mean(control),
                                   control_sample_sd=sample_sd(control), paired_advantage_mean=mean(delta),
                                   paired_advantage_sample_sd=sample_sd(delta))
            label = "one image per field" if source == "S02" else "one frame per colony and channel"
            results.append(dict(result_id=rid, task="H", source_id=source, source_name=original["source_name"],
                                method_id=code, method=original["method"], setting="Measurement timing",
                                regime="timing", budget=label, metric="peak capture fraction",
                                higher_is_better=True, primary_series="fixed", series=series))
            index.append(dict(id=rid, scope="timing", source=source, model=code, task="timing",
                              regime="timing", budget=label, folds=n, metric="peak capture fraction",
                              evidence="reports/decision_expanded/timing_settings.csv"))
            trajectory = original["series"][original["primary_series"]]
            require(trajectory["test_groups"] == n, f"Trajectory replicate mismatch {rid}")
            summary = dict(id=rid, source=source, model=code, method=original["method"], n_folds=n,
                           trajectory_nmae=trajectory["model_mean"])
            for name, policy in (("hit",code), ("fixed","fixed"), ("schedule","schedule")):
                summary[name] = mean(scores[policy])
                summary[name+"_sd"] = sample_sd(scores[policy])
            for ref in ("fixed","schedule"):
                summary["minus_"+ref] = series[ref]["paired_advantage_mean"]
                summary["minus_"+ref+"_sd"] = series[ref]["paired_advantage_sample_sd"]
            summaries.append(summary)
            for i, value in enumerate(values):
                folds.append(dict(id=rid, source=source, model=code, fold=i+1, hit=value,
                                  fixed=scores["fixed"][i], schedule=scores["schedule"][i]))
    require(len(results) == 16 and len(folds) == 64, "Incomplete timing benchmark")
    return results, summaries, folds, index


def export():
    results, summaries, folds, index = build()
    OUTPUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write("timing_settings.csv", summaries)
    write("timing_replicates.csv", folds)
    return index
