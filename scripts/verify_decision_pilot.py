"""Independent consistency checks on saved aggregate scores. No GPU inference or raw files required."""
from collections import defaultdict
from itertools import combinations
import csv
import json
from math import isclose
from statistics import mean

from .decision_summary import ROOT, VALUES, digest, group, save


def read(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def close(x, y):
    assert isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-12), (x, y)


def verify():
    episodes = read("episodes.csv")
    counts = {r["source"]: r for r in read("counts.csv")}
    controls = read("static_rounds.csv")
    matched = {}
    totals = {}
    for source in ("S05", "S06", "S07"):
        file = source + ".csv"
        for lane in ("primary", "replay"):
            record = json.loads((ROOT / lane / (source + ".json")).read_text())
            assert record["scores"] == digest(ROOT / lane / file) == digest(ROOT / "primary" / file)
            assert record["protocol"] == digest(ROOT / "protocol.md")
        units = read("primary/" + file)
        pools = group(units, ["source", "fold", "acquisition", "batch", "origin"])
        first = {}
        for key in sorted(pools, key=lambda t: int(t[-1])):
            rows = pools[key]
            ids = {r["unit"] for r in rows}
            assert len(ids) == len(rows) >= 2 and all(int(r["cells"]) >= 5 for r in rows)
            order = sorted(rows, key=lambda r: (-float(r["priority_disagreement"]),r["unit"]))
            first.setdefault(key[:-1], [r["unit"] for r in order])
            if any(int(r["scored"]) == 0 for r in rows):
                continue
            matched[key] = (rows, [u for u in first[key[:-1]] if u in ids])
        scored = [v[0] for k,v in matched.items() if k[0] == source]
        assert len(scored) == int(counts[source]["scored"])
        totals[source] = dict(rounds=len(scored), positions=sum(map(len,scored)),
                              scored_cell_windows=sum(int(r["scored"]) for rs in scored for r in rs))
    assert len(episodes) == 6 * len(matched)
    keys = ["source","fold","acquisition","batch","origin"]
    for record in episodes:
        rows, _ = matched[tuple(record[k] for k in keys)]
        model = record["model"]
        k = 1 if record["budget"]=="one" else len(rows)//2
        assert k == int(record["selected"]) and int(record["units"]) == len(rows)
        pairs = [(float(r["before_"+model]),float(r["after_"+model])) for r in rows]
        def score(ids):
            return mean(pair[int(i in ids)] for i,pair in enumerate(pairs))
        for rule in ("disagreement","recent","own_change"):
            field = "priority_" + (model if rule=="own_change" else rule)
            ranked = sorted(range(len(rows)), key=lambda i: (-float(rows[i][field]), rows[i]["unit"]))
            close(record[rule], score(set(ranked[:k])))
        if len(rows) <= 6 or k == 1:
            losses = [score(set(ids)) for ids in combinations(range(len(rows)),k)]
            close(record["random"],mean(losses))
            close(record["oracle"],min(losses))
    for r in controls:
        rows, fixed = matched[tuple(r[key] for key in keys)]
        k = 1 if r["budget"]=="one" else len(rows)//2
        for name, picks in (("fixed", fixed[:k]),
                            ("current", [v["unit"] for v in rows if int(v["rank_disagreement"])<=k])):
            close(r[name], mean(float(x["after_B03" if x["unit"] in picks else "before_B03"]) for x in rows))
    # Recover source means by multiplying the inverse count at each nested level.
    summary = read("summary.csv")
    folds = read("folds.csv")
    counter = []
    for s in summary:
        source, model, budget = (s[k] for k in ("source","model","budget"))
        def same(r):
            return r["source"] == source and r["model"] == model and r["budget"] == budget
        sub = list(filter(same,episodes))
        fs = list(filter(same,folds))
        contents = defaultdict(set)
        for r in sub:
            path = tuple(r[k] for k in keys[1:])
            for i, value in enumerate(path):
                contents[path[:i]].add(value)
        expected = defaultdict(float)
        for r in sub:
            path = tuple(r[k] for k in keys[1:])
            weight = 1.
            for i in range(len(path)):
                weight /= len(contents[path[:i]])
            for name in VALUES:
                expected[name] += weight * float(r[name])
        for name in VALUES:
            close(expected[name],s[name])
        info = dict(source=source,model=model,budget=budget,folds=len(fs))
        for ref in ("random","recent","disagreement"):
            info[ref+"_minus_own_pct"] = 100*(1-float(s["own_change"])/float(s[ref]))
            info[ref+"_wins"] = sum(float(f["own_change"])<float(f[ref]) for f in fs)
        info["disagreement_share_of_oracle_gap_pct"] = 100*(float(s["random"])-float(s["disagreement"]))/(float(s["random"])-float(s["oracle"]))
        counter.append(info)
    save("single_model.csv", counter)
    evidence = dict(coverage=totals, decisions=len(matched), policy_rows=len(episodes), summary_rows=len(summary),
                    checked_static_rows=len(controls), replay_scores_identical=True,
                    modules={path.name:digest(path) for path in sorted(ROOT.parent.parent.glob("scripts/*decision*.py"))},
                    files={str(p.relative_to(ROOT)):digest(p) for p in sorted(ROOT.rglob("*"))
                           if p.suffix in (".csv",".json",".md") and p.name not in ("verification.json","README.md")})
    (ROOT / "verification.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(totals, len(matched), "matched rounds verified")


if __name__ == "__main__":
    verify()
