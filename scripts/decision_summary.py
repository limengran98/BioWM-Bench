"""Tabulate paired policy scores from the aggregate H100 records, without raw inputs."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("reports/decision_pilot")
KEYS = ("source", "model", "budget", "fold", "acquisition", "batch", "origin")
VALUES = ("none", "random", "recent", "own_change", "disagreement", "oracle", "full")
MODELS = ("B03", "B04", "B05")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def group(rows, keys):
    bins = defaultdict(list)
    for row in rows:
        bins[tuple(row[k] for k in keys)].append(row)
    return bins


def aggregate(rows, keys):
    return [{**dict(zip(keys, key)), **{v: mean(r[v] for r in sub) for v in VALUES}}
            for key, sub in sorted(group(rows, keys).items())]


def policies(rows, model, k):
    n = len(rows)
    if not 0 < k < n:
        raise ValueError("budget out of range")
    base = [float(r["before_" + model]) for r in rows]
    full = [float(r["after_" + model]) for r in rows]
    gains = [a - b for a, b in zip(base, full)]
    def loss(rule):
        ids = [i for i, r in enumerate(rows) if int(r["rank_" + rule]) <= k]
        assert len(ids) == k
        return mean(full[i] if i in ids else base[i] for i in range(n))
    results = dict(none=mean(base), random=mean(base) - (k / n) * mean(gains),
                   recent=loss("recent"), own_change=loss(model), disagreement=loss("disagreement"),
                   oracle=mean(base)-sum(sorted(gains, reverse=True)[:k])/n, full=mean(full))
    assert all(isfinite(v) and v >= -1e-10 for v in results.values())
    assert all(results["oracle"] <= results[x] + 1e-12 for x in VALUES[1:5])
    return results


def collect(src):
    primary = ROOT / "primary" / (src + ".csv")
    for lane in ("primary", "replay"):
        path = ROOT / lane / primary.name
        receipt = json.loads(path.with_suffix(".json").read_text())
        assert receipt["lane"] == lane and receipt["source"] == src and "H100" in receipt["device"]
        assert digest(primary) == receipt["scores"] == digest(path)
        assert digest(ROOT / "protocol.md") == receipt["protocol"]
        assert digest(Path(__file__).with_name("decision_pilot.py")) == receipt["code"]
    with primary.open() as stream:
        units = list(csv.DictReader(stream))
    batches = group(units, ["fold", "acquisition", "batch", "origin"])
    episodes = []
    discarded = 0
    for (fold, acq, batch, origin), rows in batches.items():
        assert len({r["unit"] for r in rows}) == len(rows) >= 2
        for rule in ("recent", "disagreement", *MODELS):
            order = sorted(rows, key=lambda r: (-float(r["priority_" + rule]), r["unit"]))
            assert [int(r["rank_" + rule]) for r in order] == list(range(1, len(rows)+1))
        if min(int(r["scored"]) for r in rows) == 0:
            discarded += 1
            continue
        for model in MODELS:
            for label, k in (("one", 1), ("half", len(rows)//2)):
                episodes.append(dict(source=src, model=model, budget=label, fold=fold,
                                     acquisition=acq, batch=batch, origin=origin,
                                     units=len(rows), selected=k, **policies(rows, model, k)))
    assert len(batches) == sum(r["acquisition_windows"] for r in receipt["folds"].values())
    assert sum(int(r["cells"]) for r in units) == sum(r["cell_windows"] for r in receipt["folds"].values())
    info = dict(source=src, folds=len(receipt["folds"]), acquisitions=len({r["acquisition"] for r in episodes}),
                eligible=len(batches), excluded=discarded, scored=len(batches)-discarded,
                candidates=len(units), eligible_cells=sum(int(r["cells"]) for r in units),
                scored_cells=sum(int(r["scored"]) for r in units),
                read_cells=sum(int(r["measured"]) for r in units))
    return episodes, info


def tabulate(episodes):
    by_batch = aggregate(episodes, KEYS[:6])
    acquisitions = aggregate(by_batch, KEYS[:5])
    folds = aggregate(acquisitions, KEYS[:4])
    summary = aggregate(folds, KEYS[:3])
    splits = group(folds, KEYS[:3])
    for r in summary:
        sub = splits[tuple(r[k] for k in KEYS[:3])]
        r["folds"] = len(sub)
        for ref in ("random", "recent", "own_change"):
            diff = [row[ref] - row["disagreement"] for row in sub]
            r[f"{ref}_delta"] = mean(diff)
            assert isclose(mean(diff), r[ref] - r["disagreement"], abs_tol=1e-12)
            r[f"{ref}_delta_sd"] = stdev(diff)
            r[f"{ref}_wins"] = sum(d > 0 for d in diff)
            r[f"{ref}_pct"] = 100 * mean(diff) / r[ref]
    return acquisitions, folds, summary


def main():
    episodes, counts = [], []
    for src in ("S05", "S06", "S07"):
        data, count = collect(src)
        episodes.extend(data)
        counts.append(count)
        print(count)
    acqs, folds, summary = tabulate(episodes)
    for filename, rows in (("counts", counts), ("episodes", episodes), ("acquisitions", acqs),
                           ("folds", folds), ("summary", summary)):
        save(filename+".csv", rows)
    print("source model budget none random recent own disagreement oracle full | vs random % (wins) vs recent % (wins)")
    for r in summary:
        print(r["source"], r["model"], r["budget"], *(f"{r[k]:.5f}" for k in VALUES),
              "|", *(f"{r[k+'_pct']:+.2f}% ({r[k+'_wins']}/{r['folds']})" for k in ("random", "recent")))


if __name__ == "__main__":
    main()
