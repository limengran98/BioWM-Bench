"""Pair B at each budget, recalculate every model AUC and compare matched conditions."""
from pathlib import Path
import json
from statistics import mean
import numpy as np
from .common import OUT, archive, groups, read, write


def trajectory(r):
    obj = json.loads((Path("docs/report-figures") / r["primary_path"]).read_text())
    if r["source"] in ("O04", "O10"):
        group = obj["queries" if r["source"] == "O04" else "donors"]
        trials = [d[r["code"]]["curve"] for d in group.values()]
    else:
        part = obj["scores"][r["code"]] if "scores" in obj else obj
        trials = [part.get("points",part.get("budgets"))]
    budgets = [p["budget"] for p in trials[0]]
    assert all([p["budget"] for p in t] == budgets for t in trials)
    vals = np.mean([[next(p[c] for c in ("query_macro_energy","energy_distance","score") if c in p)
                     for p in t] for t in trials],axis=0)
    np.testing.assert_allclose(np.trapz(vals,budgets)/max(budgets),float(r["model"]),rtol=1e-6)
    return budgets,vals


def run():
    curves = {(k,r["fold"],r["control"]):r for p in OUT.glob("transfer_*.csv") for r in read(p)
              for k in r["ids"].split()}
    rows = []
    for r in archive():
        if r["task_id"]!="B":
            continue
        budgets,values = trajectory(r)
        for j,(budget,y) in enumerate(zip(budgets,values)):
            cols = {}
            for name in ["published","control","affine"]:
                ctrl = curves[r["id"],r["unit"],name]
                assert budgets == list(map(int,ctrl["budgets"].split()))
                cols[name] = float(ctrl["energies"].split()[j])
            rows.append(dict(id=r["id"],source=r["source"],method=r["code"],fold=r["unit"],budget=budget,
                             stage="zero" if j==0 else "final" if j==len(budgets)-1 else "intermediate",
                             score=y,**cols))
        rows.append(dict(id=r["id"],source=r["source"],method=r["code"],fold=r["unit"],budget="AUC",
                         stage="auc",score=float(r["model"]),**{k:float(curves[r["id"],r["unit"],k]["auc"])
                                                               for k in cols}))
    write("budget_groups.csv",rows)
    totals = []
    for (rid,stage),entries in groups(rows,"id","stage").items():
        data = {k:mean(z[k] for z in entries) for k in ("score","published","control","affine")}
        mar = np.array([z["score"]-z["affine"] for z in entries])
        totals.append(dict(id=rid,source=entries[0]["source"],method=entries[0]["method"],stage=stage,n=len(entries),
                           **data,groups_affine_wins=int((mar>0).sum()),min_gap=min(mar),max_gap=max(mar)))
    write("budget_summary.csv",totals)
    for stage in ("zero","auc","final"):
        arr = [r for r in totals if r["stage"]==stage]
        print(stage,len(arr),{key:sum(r[key]<r["score"] for r in arr) for key in ("published","control","affine")},
              sum(r["groups_affine_wins"] for r in arr),sum(r["n"] for r in arr))


if __name__=="__main__":
    run()
