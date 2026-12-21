"""Check the zero-support endpoint for the two pooled-shift new-target protocols."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import csv

HERE = Path(__file__).resolve().parent
FILES = HERE.parent / "reconstruction"
with (FILES / "comparisons.csv").open() as f:
    meta = {r["id"]: r for r in csv.DictReader(f) if r["task"] == "B"}
# Same IDs as the O03 and O07novel jobs in scripts/reconstruction/transfer.py.
targets = [f"F{i}" for i in (*range(212, 219), 222, 223, 225, 226)]
groups = defaultdict(list)
with (FILES / "budget_groups.csv").open() as f:
    for row in csv.DictReader(f):
        if row["id"] in targets and row["stage"] == "zero":
            assert int(row["budget"]) == 0
            groups[row["id"]].append(row)
summary = []
for rid in targets:
    scores = groups[rid]
    assert len(scores) == len({r["fold"] for r in scores}) == int(meta[rid]["n"])
    record = {k:meta[rid][k] for k in ("id", "source", "model", "setting", "n")}
    for name in ("score", "control", "affine"):
        record[name+"_mean_ED"] = mean(float(r[name]) for r in scores)
        if name != "score":
            record[name+"_wins_vs_model"] = sum(float(r[name]) < float(r["score"]) for r in scores)
    summary.append(record)
assert len(meta) == 23 and len(summary) == 11
assert sum(int(r["n"]) for r in summary) == 54
assert all(r["control_wins_vs_model"] == r["affine_wins_vs_model"] == int(r["n"]) for r in summary)
with (HERE / "transfer_zero_check.tsv").open("w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]), delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(summary)
