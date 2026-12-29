"""Export the 96 location settings from fold scores without modifying the v1 snapshot."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.catalog_stats import sample_sd
from biowm.catalog import reference_results

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "reports" / "decision_expanded"
OUTPUT = BASE / "biowm" / "measurement_results_v2.json"


def records(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def build():
    original = reference_results(task="A1", archive_v1=True)["results"]
    names = {(r["source_id"], r["method_id"]): r for r in original}
    folds = defaultdict(list)
    for r in records("folds.csv"):
        folds[r["source"], r["model"], r["mode"], r["budget"]].append(r)
    results = []
    for item in records("decision_index.csv"):
        if item["scope"] != "expanded":
            continue
        source, method = item["source"], item["model"]
        mode, budget = item["regime"], item["budget"]
        group = folds.pop((source, method, mode, budget))
        assert len(group) == len({r["fold"] for r in group}) == int(item["folds"])
        policies = ["disagreement", "own", "recent", "fixed"]
        if mode == "multi":
            policies += ["blind", "own_blind"]
        series = {}
        control = [float(r["random"]) for r in group]
        for policy in policies:
            errors = [float(r[policy]) for r in group]
            advantage = [x - y for x, y in zip(control, errors)]
            series[policy] = {
                "test_groups": len(group),
                "control": "uniform random selection at the same budget",
                "model_mean": mean(errors),
                "model_sample_sd": sample_sd(errors),
                "control_mean": mean(control),
                "control_sample_sd": sample_sd(control),
                "paired_advantage_mean": mean(advantage),
                "paired_advantage_sample_sd": sample_sd(advantage),
                "wins": sum(x > 0 for x in advantage),
            }
        pair = names[source, method]
        results.append({
            "result_id": item["id"], "task": "D",
            "source_id": source, "source_name": pair["source_name"],
            "method_id": method, "method": pair["method"],
            "setting": f"Imaging location selection ({mode}, {budget})",
            "regime": mode, "budget": budget, "metric": "nMAE",
            "primary_series": "disagreement", "series": series,
        })
    assert not folds and len({r["result_id"] for r in results}) == len(results) == 96
    return results


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
