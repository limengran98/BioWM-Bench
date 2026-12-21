"""Verify release tables, added training runs and the external-evaluation access map."""
import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean
from biowm.external_benchmark import support

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/expanded"
DOCS = ROOT / "docs"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    with (DOCS/"population-validation.json").open(encoding="utf-8") as f:
        validation = json.load(f)["folds"]
    recorded = {(r["key"], r["fold"]): r for r in validation}
    require(len(recorded) == len(validation) == 59, "RNA reference folds")
    runs = defaultdict(list)
    for folder, n in (("primary", 366), ("additional", 122)):
        data = rows(BASE/folder/"folds.csv")
        require(len(data) == n, "seed count")
        for r in data:
            key = r["task"] + "_" + r["source"]
            runs[key, r["method"], int(r["fold"])].append(r)
    pairs = rows(BASE/"new_pairs.csv")
    require(len(runs) == len(pairs) == 244, "new pairs")
    for r in pairs:
        key = (r["key"], r["method"], int(r["fold"]))
        parts = runs.pop(key)
        seeds = int(r["seeds"])
        require(len(parts) == len({p["seed"] for p in parts}) == seeds, key)
        for name, column in (("model", "score"), ("control","persistence_or_control"), ("affine","affine")):
            actual = mean(float(p[column]) for p in parts)
            require(isclose(float(r[name]), actual, rel_tol=1e-7, abs_tol=1e-8), (key, name, actual, r[name]))
        if key[1] == "devo" and key[0] != "B_M04":
            val = recorded.pop((key[0], key[2]))
            require(all(isclose(float(r["control"]), val[c], rel_tol=1e-7, abs_tol=1e-8)
                        for c in ("score","control","archived_control")), "external baseline")
    require(not recorded and not runs, "extra rows")
    matrix = support()
    active = {(r["paper_task"], r["source"]) for r in rows(DOCS/"external-validation.csv")}
    traj = rows(DOCS/"trajectory-validation.csv")
    archive = json.loads((ROOT/"biowm/external_v2.json").read_text())
    checks = {(r["source"],r["paper_task"],r["fold"]):float(r["after_nmae"]) for r in traj}
    require(len(checks) == len(traj) == 76, "trajectory validation folds")
    for source, tasks in archive.items():
        for spec in tasks.values():
            letter = spec["paper_task"]
            active.add((letter, source))
            for fold, v in spec["folds"].items():
                require(isclose(checks.pop((source, letter, fold)), v["reference"], rel_tol=1e-6, abs_tol=1e-7),
                        (source, letter, fold))
    require(not checks, "unexpected trajectory rows")
    items = []
    totals = Counter((r["task"], r["source"]) for r in rows(BASE/"settings_406.csv"))
    for row in matrix:
        task = row["paper_task"]
        for source in row["archived_sources"]:
            cli, route = row["external"].get(source,""), row["checkout"].get(source,"")
            require(cli or route, (task,source))
            if cli:
                active.remove((task,source))
            items.append(dict(task=task,source=source,settings=totals.pop((task,source)),main_cli=cli,
                              checkout=route, guide="external-benchmark.md" if cli else "",
                              additional_guide=("location-policies.md" if task=="G" else
                                                "population-submissions.md") if route else ""))
    require(not totals and not active and len(items)==43 and sum(i["settings"] for i in items)==406, "inventory")
    location = rows(DOCS/"location-validation.csv")
    require(len(location)==96 and all(max(float(r["own_abs_diff"]),float(r["disagreement_abs_diff"])) < 1e-10
                                      for r in location), "policy mismatch")
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(items[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-map", action="store_true", help="regenerate docs/access.csv after validating")
    args = parser.parse_args()
    content = verify()
    if args.write_map:
        (DOCS/"access.csv").write_text(content, encoding="utf-8", newline="\n")
    else:
        require((DOCS/"access.csv").read_text(encoding="utf-8")==content, "stale access map")
    print("Verified 488 runs, 244 added group scores and access records for 43 task-source pairs.")
