"""Verify the original archive by default or an explicitly pinned fresh first tranche."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev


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
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--partial", action="store_true")
cli.add_argument("--reference-sha256", help="SHA-256 recorded after an independent 154-run fit")
args = cli.parse_args()
partial = args.partial
X = P/"expanded"
output = X/"primary"
previous = P/"results_full"/"evidence.json"
archive_sha = "3474cf3a9515c6d4d46ce4ae2df1e411a40d84fc716e3273290b0472678b0cc2"
mode = "archive" if args.reference_sha256 is None else "independent_refit"
reference_sha = archive_sha if mode == "archive" else args.reference_sha256
reference_bytes = previous.read_bytes()
if hashlib.sha256(reference_bytes).hexdigest() != reference_sha:
    raise ValueError(f"First-tranche evidence digest mismatch ({mode})")
original=json.loads(reference_bytes)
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
    for rep in range(1,4):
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
                assert run["backend"]["seed"]==run["seed"]
                if rel.as_posix() not in original:
                    first=original[f"run1/{method}/{key}/{fold}"]
                    assert run["grid_sha256"]==sha(X/"seedgrid.py")
                    assert run["data_seed"]==first["run"]["seed"]
                    for name in ("adapter_sha256","manifest_sha256","predicted_shape"):
                        assert run[name]==first["run"][name]
                    for name,ref in first["metrics"]["scores"].items():
                        if name!="model": assert isclose(ref,metrics["scores"][name],abs_tol=1e-10)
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
        reps=[i for i in range(1,4) if sum(r["replicate"]==i for r in rows)==len(folds)]
        rows=[r for r in rows if r["replicate"] in reps]
        if not rows: continue
        means=[mean(r["score"] for r in rows if r["replicate"]==rep) for rep in reps]
        vals={k:mean(r[k] for r in rows) for k in ("score","persistence_or_control","affine")}
        budgets={k:mean(r[k] for r in rows) if rows[0][k]!="" else "" for k in ("budget_zero","budget_mid","budget_max")}
        summary.append(dict(task=key[0],source=key[2:],method=method,folds=len(folds),training_seeds=len(reps),
                            metric=rows[0]["metric"],**vals,**budgets,seed_sd=stdev(means) if len(means)>1 else "",
                            seconds=sum(r["seconds"] for r in rows),first_seed=means[0],
                            seed_2=means[reps.index(2)] if 2 in reps else "",seed_3=means[reps.index(3)] if 3 in reps else ""))
        print(key,method,"n",len(rows),"score",round(vals["score"],6),"reference",round(vals["persistence_or_control"],6),
              "affine",round(vals["affine"],6),"seeds",[round(v,6) for v in means])

assert len(original)==154
for tag in original: assert raw[tag]==original[tag],tag
if not partial:
    assert len(records)==366 and len(summary)==28
    assert all(r["training_seeds"]==3 for r in summary)
write_csv("folds.csv",records)
write_csv("summary.csv",summary)
write_csv("E_remaining.csv",[r for r in summary if "E_"+r["source"] in EXTRA and r["task"]=="E"])
(output/"evidence.json").write_text(json.dumps(raw,indent=2,allow_nan=False))
(output/"audit.json").write_text(json.dumps(dict(verified_runs=len(records), expected_runs=366,
    original_verified=len(original),complete=len(records)==366,verified_at=__import__("datetime").datetime.now().astimezone().isoformat(),
    evidence_sha256=sha(output/"evidence.json"),reference_sha256=reference_sha,reference_mode=mode),indent=2))
print("verified",len(records),"runs")
