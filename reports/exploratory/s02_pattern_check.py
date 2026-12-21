"""Descriptive split by period on S02. Uses archived counts, without refitting."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
FILES = HERE.parent / "reconstruction"
POLICIES = {"schedule":"direct", "B03":"GRU", "B06":"LatentODE",
            "last_frame_and_schedule":"GRU_last_and_schedule"}
with (FILES/"s02_fields.csv").open() as f:
    data = defaultdict(dict)
    for r in csv.DictReader(f):
        field = r["field"]
        if r["policy"] in POLICIES:
            assert r["policy"] not in data[field]
            data[field][r["policy"]] = r
with (FILES/"s02_direct.csv").open() as f:
    programs = {r["field"]:r["program"] for r in csv.DictReader(f)
                if r["policy"]=="schedule" and r["split"]=="heldout_replicate"}
assert len(data)==len(programs)==66
for field, policies in data.items():
    assert set(policies)==set(POLICIES)
    assert len({tuple(r[k] for k in ("fold","peaks","novel_peaks","choices","novel_windows"))
                for r in policies.values()})==1
def n(field, col, which, policy="schedule"):
    row=data[field][policy]
    total=int(row[col])
    novel=int(row["novel_"+("windows" if col=="choices" else col)])
    return {"all":total, "seen":total-novel, "unseen":novel}[which]

def summarize(fields, cohort, subset):
    folds = defaultdict(list)
    for field in fields:
        if n(field, "peaks", subset):
            folds[data[field]["schedule"]["fold"]].append(field)
    keep = sorted(f for group in folds.values() for f in group)
    assert len(keep)==len(fields)
    row=dict(cohort=cohort, pattern_30_slots=subset, replicates=len(folds),
             fields=len(keep), distinct_full_programs=len({programs[f] for f in keep}),
             decisions=sum(n(f,"choices",subset) for f in keep), peaks=sum(n(f,"peaks",subset) for f in keep))
    for method,name in POLICIES.items():
        rates={f:n(f,"hits",subset,method)/n(f,"peaks",subset) for f in keep}
        # Same field-then-replicate averaging as the main endpoint.
        rate=mean(mean(rates[f] for f in g) for g in folds.values())
        row[name+"_pct"]=round(rate*100,5)
        if method=="schedule":
            direct=rates
        else:
            row[name+"_fields_above_direct"]=sum(rates[f]>direct[f] for f in keep)
        row[name+"_pooled_pct"]=round(sum(n(f,"hits",subset,method) for f in keep)*100/row["peaks"],5)
    return row

novel_fields=sorted(f for f in data if n(f,"peaks","unseen"))
assert len(novel_fields)==20
rows=[summarize(sorted(data),"all_fields",s) for s in ("all","seen")]
for label in ("all_periods","period20","period30"):
    fields=[f for f in novel_fields if label=="all_periods" or f.endswith("_"+label)]
    for subset in ("seen","unseen"):
        rows.append(summarize(fields,"rep1_novel_fields_"+label,subset))
assert [round(rows[0][k+"_pct"],2) for k in ["direct","GRU","LatentODE"]]==[69.75,52.87,53.72]
assert [round(rows[3][k+"_pct"],2) for k in ["direct","GRU","LatentODE"]]==[69.13,79.51,80.39]
with (HERE/"s02_pattern_check.tsv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
