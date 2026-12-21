"""Local paths and common evidence readers for the supplementary comparisons."""
import csv
import json
import os
from pathlib import Path
from collections import defaultdict

BASE = Path(os.getenv("BIOWM_PAYLOAD", "persistent/biowm-share/payload"))
OUT = Path(os.getenv("BIOWM_AUDIT", "reports/reconstruction"))
OUT.mkdir(exist_ok=True, parents=True)
CAT = json.loads(Path("biowm/reference_results_v1.json").read_text())["results"]
BY_ID = {r["result_id"]: r for r in CAT}


def read(path, delimiter=","):
    with Path(path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write(name, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(name)
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def groups(rows, *cols):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[c] for c in cols)].append(r)
    return out


def archive():
    rows = read("docs/report-figures/atlas_fold_source_data.tsv", "\t")
    for r in rows:
        if r["id"] in BY_ID:
            meta = BY_ID[r["id"]]
            r.update(source=meta["source_id"], code=meta["method_id"], task_id=meta["task"])
            yield r
