"""Build the packaged 56 B/E records and group data from both unrounded release tables.

Run python -m scripts.build_expanded_catalog [--check] from a source checkout.
No model import or retraining is required.
"""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import argparse
import csv
import json
import math

from scripts.catalog_stats import sample_sd
from biowm.catalog import PAPER_TASKS, evaluated_methods, reference_results

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "reports" / "expanded"
PACKAGE = ROOT / "biowm"
# Same transfer protocols as these pre-existing entries. Use them only for
# names and units. In particular never substitute their sampled control scores.
TRANSFER = {
    "E_O03": "F212", "E_O04": "F219", "E_O07known": "F221", "E_O07novel": "F226",
    "E_O08": "F228", "E_O09all": "F229", "E_O09known": "F230", "E_O10": "F233",
}
VALUES = ("score", "reference_1", "reference_2")


def records(name):
    with (SCORES / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def added_record(row, pairs, mid, template):
    """Aggregate across groups after within-group averaging over training seeds."""
    key = PAPER_TASKS[row["task"]][0]
    if (template["source_id"], template["task"]) != (row["source"], key):
        raise ValueError(f"Wrong protocol template for {row['id']}")
    primary = template["primary_series"]
    model = [float(p["score"]) for p in pairs]
    control = [float(p["reference_1"]) for p in pairs]
    gains = [c - m for m, c in zip(model, control, strict=True)]

    def sd(scores):
        return sample_sd(scores) if len(scores) > 1 else None

    return {
        "result_id": row["id"], "task": key, "source_id": row["source"],
        "source_name": template["source_name"], "method_id": mid,
        "method": row["method"], "setting": template["setting"],
        "protocol": row["protocol"], "metric": template["metric"], "primary_series": primary,
        "series": {primary: {
            "test_groups": len(pairs), "control": template["series"][primary]["control"],
            "model_mean": mean(model), "model_sample_sd": sd(model),
            "control_mean": mean(control), "control_sample_sd": sd(control),
            "paired_advantage_mean": mean(gains), "paired_advantage_sample_sd": sd(gains),
        }},
    }


def build():
    """Cross-check the complete archive, including the 350 unchanged records."""
    previous = reference_results(archive_v2=True)["results"]
    by_id = {r["result_id"]: r for r in previous}
    population = {r["source_id"]: r for r in previous if r["task"] == "A2"}
    method_ids = {v["score_name"]: k for k, v in evaluated_methods().items()}
    paired = defaultdict(list)
    for p in records("paired_1595.csv"):
        paired[p["id"]].append(p)
    settings = records("settings_406.csv")
    ids = {s["id"] for s in settings}
    if (len(ids) != len(settings) or set(paired) != ids or len(ids) != 406
            or set(by_id) | {f"X{i:03}" for i in range(1, 57)} != ids
            or sum(map(len, paired.values())) != 1595):
        raise ValueError("Mismatched setting or group inventory")
    additions = []
    comparisons = {}
    for s in settings:
        rid = s["id"]
        pairs = paired[rid]
        mid = method_ids[s["method"]]
        if (len(pairs) != int(s["groups"]) or len({p["group"] for p in pairs}) != len(pairs)
                or any(p[k] != s[k] for p in pairs for k in ("source", "task", "method", "protocol",
                                                             "metric", "better", "first", "second"))):
            raise ValueError(f"{rid}: inconsistent group labels")
        for key in VALUES:
            values = [float(p[key]) for p in pairs]
            if not all(map(math.isfinite, values)) or not math.isclose(mean(values), float(s[key]), abs_tol=1e-12, rel_tol=1e-12):
                raise ValueError(f"{rid}: invalid group scores for {key}")
        if rid in by_id:
            item = by_id[rid]
        else:
            if s["series"] != "extension" or s["task"] not in ("B", "E"):
                raise ValueError(f"{rid}: unexpected new score")
            template = population[s["source"]] if s["task"] == "B" else by_id[TRANSFER[s["protocol"]]]
            item = added_record(s, pairs, mid, template)
            additions.append(item)
        primary = item["series"][item["primary_series"]]
        if ((item["source_id"], item["method_id"], item["task"]) != (s["source"], mid, PAPER_TASKS[s["task"]][0])
                or primary["test_groups"] != len(pairs)
                or not math.isclose(primary["model_mean"], float(s["score"]), abs_tol=1e-10)
                or not math.isclose(primary["control_mean"], float(s["reference_1"]), abs_tol=1e-10)):
            raise ValueError(f"{rid}: reference scores disagree with released scores")
        comparisons[rid] = {
            "paper_task": s["task"], "protocol": s["protocol"], "metric": s["metric"],
            "better": s["better"], "first": s["first"], "second": s["second"],
            "groups": [{"group": p["group"], **{k: float(p[k]) for k in VALUES}} for p in pairs],
        }
    return additions, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare to installed JSON without writing")
    args = parser.parse_args()
    additions, comparisons = build()
    outputs = {"expanded_results.json": additions, "paired_groups.json": comparisons}
    for name, data in outputs.items():
        path = PACKAGE / name
        if args.check:
            if json.loads(path.read_text(encoding="utf-8")) != data:
                raise SystemExit(f"Catalog mismatch in {name}")
        else:
            # One record per line keeps a changed score easy to inspect.
            def dump(x):
                return json.dumps(x, ensure_ascii=False, allow_nan=False)
            if isinstance(data, dict):
                text = "{\n" + ",\n".join(f"{dump(k)}: {dump(v)}" for k, v in data.items()) + "\n}\n"
            else:
                text = "[\n" + ",\n".join(map(dump, data)) + "\n]\n"
            path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(additions)} new settings, {len(comparisons)} total, "
          f"{sum(len(c['groups']) for c in comparisons.values())} paired groups")


if __name__ == "__main__":
    main()
