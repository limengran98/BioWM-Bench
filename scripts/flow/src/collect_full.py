"""Verify and summarize only the requested pilot runs. No training or source-data export."""
import csv
from collections import defaultdict
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev
import sys


P = Path(__file__).resolve().parent.parent
RESULTS = P / "runs"
EXPECTED = {"B_M04":[1,2], "B_O01":[480,600], "B_O02":[60,120], "B_O03":[1,2],
            "B_O04":[5760,7200], "B_O06":[360,960],
            "E_O04":[1,2,3,4,5], "E_O08":[1,2,3], "E_O10":[1,2,3]}
EXTRA = {"E_O03":list(range(1,7)), "E_O07known":[1], "E_O07novel":[1,2,3],
         "E_O09known":list(range(1,15)), "E_O09all":list(range(1,15))}
EXPECTED.update(EXTRA)
METHODS = ("devo","cellflow")
records = []
summary = []
raw = {}
partial = "--partial" in sys.argv
label = "interim_full" if partial else "results_full"
output = P/label
output.mkdir(exist_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name,rows):
    if rows:
        with (output/name).open("w",encoding="utf-8-sig",newline="") as fp:
            writer = csv.DictWriter(fp, list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


for key,folds in EXPECTED.items():
    for rep in (range(1,4) if key in ("E_O04","E_O08") else [1]):
        for fold in folds:
            reference=None
            for method in METHODS:
                rel=Path(f"run{rep}")/method/key/str(fold)
                root=RESULTS/rel
                if partial and not (root/"metrics.json").exists(): continue
                run=json.loads((root/"run.json").read_text())
                metrics=json.loads((root/"metrics.json").read_text())
                assert run["pred_sha256"]==metrics["pred_sha256"]==sha(root/"pred.npy")
                adapter=run.get("adapter_module",method+"_adapter")
                assert adapter in ((method+"_adapter","cf_multi") if method=="cellflow" else ("devo_adapter",))
                assert run["adapter_sha256"]==sha(P/"src"/(adapter+".py"))
                runner="donors.py" if key=="E_O10" else "pilot.py" if rep==1 else "replicate.py"
                runner={"B_M04":"imaging.py","B_O03":"guide.py","E_O08":("combo.py" if rep==1 else "repeat_combo.py")}.get(key,runner)
                if key in EXTRA:
                    runner="plates.py" if key.startswith("E_O09") else "pooled.py"
                assert run["runner_sha256"]==sha(P/"src"/runner)
                ckpt=root/("weights.pt" if method=="devo" else "cellflow_params.msgpack")
                assert ckpt.stat().st_size>0
                assert run["steps"]==(3600 if key=="E_O10" else 1000) and run["width"]==256 and run["batch"]==128
                assert run["seed"]==(20261123 if key=="E_O10" else 20261122)+fold+(rep-1)*100000
                assert metrics["archive_control_check"]=="PASS"
                for doc in (run,metrics):
                    assert (doc["method"],doc["fold"],doc["key"])==(method,fold,key)
                vals=metrics["scores"]
                assert all(isfinite(n) for n in vals.values())
                x=vals["persistence"] if key.startswith("B") else vals["control"]
                refs=(x,vals["affine"])
                if reference is not None:
                    assert refs==reference
                reference=refs
                if key.startswith("B"):
                    if key not in ("B_M04","B_O03"):
                        assert all(len(draws)==32 for draws in metrics["draws"].values())
                        for name,draws in metrics["draws"].items():
                            assert isclose(mean(draws),vals[name])
                    curve=[""]*3
                else:
                    curve=metrics["curves"]["model"]
                    for name,pts in metrics["curves"].items():
                        assert len(pts)==(2 if key in ("E_O03","E_O09known","E_O09all") else 3)
                        assert isclose((sum(pts)+sum(pts[1:-1]))/(2*(len(pts)-1)),vals[name])
                    if len(curve)==2: curve=[curve[0],"",curve[1]]
                records.append(dict(task=key[0],source=key[2:],method=method,replicate=rep,
                                    fold=fold,seed=run["seed"],steps=run["steps"],metric=metrics["metric"],
                                    score=vals["model"],persistence_or_control=x,affine=vals["affine"],
                                    budget_zero=curve[0],budget_mid=curve[1],budget_max=curve[2],
                                    seconds=run["wall_seconds"],negative_fraction_raw=run["negative_fraction"],
                                    archive_controls=metrics["archive_control_check"],pred_sha256=run["pred_sha256"]))
                raw[rel.as_posix()]={"run":run,"metrics":metrics,"checkpoint_sha256":sha(ckpt)}

for key, folds in EXPECTED.items():
    for method in METHODS:
        rows=[r for r in records if r["task"]+"_"+r["source"]==key and r["method"]==method]
        if not rows: continue
        reps=sorted(set(r["replicate"] for r in rows))
        means=[mean(r["score"] for r in rows if r["replicate"]==rep) for rep in reps]
        vals={k:mean(r[k] for r in rows) for k in ("score","persistence_or_control","affine")}
        budgets={k:mean(r[k] for r in rows) if rows[0][k]!="" else "" for k in ("budget_zero","budget_mid","budget_max")}
        summary.append(dict(task=key[0],source=key[2:],method=method,folds=len(folds),training_seeds=len(reps),
                            metric=rows[0]["metric"],**vals,**budgets,seed_sd=stdev(means) if len(means)>1 else "",
                            seconds=sum(r["seconds"] for r in rows),first_seed=means[0],
                            seed_2=means[1] if len(means)>1 else "",seed_3=means[2] if len(means)>2 else ""))
        print(key,method,"n",len(rows),"score",round(vals["score"],6),"reference",round(vals["persistence_or_control"],6),
              "affine",round(vals["affine"],6),"seeds",[round(v,6) for v in means])

if not partial:
    assert len(records)==154 and len(summary)==28
write_csv("folds.csv",records)
write_csv("summary.csv",summary)
write_csv("E_remaining.csv",[r for r in summary if "E_"+r["source"] in EXTRA and r["task"]=="E"])
(output/"evidence.json").write_text(json.dumps(raw,indent=2,allow_nan=False))
print("verified",len(records),"models")
