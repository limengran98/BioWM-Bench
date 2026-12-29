"""Descriptive follow-up on eight E panels and four additional methods.

From the BioWM-Bench root:
    bash RUN_BIOWM.sh -- -u "$P/expanded/specificity_ext.py"
No model fitting or hypothesis tests. All control panels are verified against
the original E archive before scoring a new method. Seeds are scored separately,
then scores are averaged within a fold. Folds, not seeds, are the outer units.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import diagnostics as d
import numpy as np
from scripts.specificity import panels, score, inputs

HERE = Path(__file__).resolve()
DEST = HERE.parent/"specificity_ext"
OLD = d.pilot.REF.parent/"specificity"
# Reuse a manifest only, never the archived method's predictions.
IDS = {
    "E_O03":range(212,219), "E_O04":(219,220), "E_O07known":(221,224),
    "E_O07novel":(222,223,225,226), "E_O08":(227,228), "E_O09all":(229,231),
    "E_O09known":(230,232), "E_O10":(233,234),
}
METHODS = dict(devo=3,cellflow=3,extratrees=1,rbf_krr=1)
PRED = ("model","control","shifted")
FIELDS = tuple(score.METRICS)+("repeatability",)
STAGES = ("zero","auc","final")
EPS = 1e-10


def same(x,y,tag):
    if x in (None,"") or y in (None,""):
        assert x in (None,"") and y in (None,""), (tag,x,y)
        return 0.
    x,y = float(x),float(y)
    assert np.isfinite([x,y]).all() and abs(x-y)<=1e-10+1e-8*abs(y), (tag,x,y)
    return abs(x-y)


def load_tsv(name):
    with (OLD/(name+".tsv")).open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp,delimiter="\t"))


def predictions(key,k,metric,p):
    """Pass the saved role ordering to the unmodified archival panel builders."""
    root = metric.parent.parent
    i = IDS[key][0]
    if key=="E_O04":
        assert p.ndim==3 and len(p)==1
        return panels.duration(k,root,dict(query=p[0]))
    if key=="E_O10":
        return panels.donor_panels(k,root,dict(query=p))
    if key in d.plates.SETS:
        return panels.plates(k,metric,dict(query=p[:,0],support=p[:,1]))
    if key=="E_O08":
        _,_,parts,_,_ = d.combo.data(k)
        roles = d.combo.ROLES
    else:
        _,_,roles,parts,_,_ = d.pooled.data(key,k)
    sizes = [len(t["controls"]) for t in parts]
    assert len(p)==sum(sizes)
    pieces = np.split(p,np.cumsum(sizes)[:-1])
    return panels.perturbations(i,k,root,dict(zip(roles,pieces,strict=True)))


def repeatability(group):
    if len(group)<2:
        return None
    digest=hashlib.sha256()
    for q in group:
        digest.update(np.ascontiguousarray(q.truth).tobytes())
        digest.update(str(q.truth.shape).encode())
    return float(score.split_half(group,score.SEED+int(digest.hexdigest()[:8],16)))


def evaluate(key,k,metric,p,reps,validate=False):
    """Use original grouping and correction. Keep no labels in exported tables."""
    rows = []
    for b,queries in predictions(key,k,metric,p):
        contexts = defaultdict(list)
        for q in queries:
            contexts[q.context].append(q)
        for j,group in enumerate(contexts.values()):
            if validate and b==0:
                reps[j]=repeatability(group)
            result = score.evaluate_panel(group)
            for m,item in result.items():
                values = {field:(float(v) if v is not None else None) for field,v in item.items()}
                assert all(v is None or np.isfinite(v) for v in values.values())
                rows.append(dict(budget=int(b),panel=j,conditions=len(group),predictor=m,
                                 repeatability=reps[j],**values))
    return rows


def aggregate(rows,grid):
    points,folds=[],[]
    for m in PRED:
        curve=[]
        for b in grid:
            part = [r for r in rows if r["predictor"]==m and r["budget"]==b]
            assert part
            values = {field:score.avg_valid(part,field,"conditions" if field in score.ERRORS else None)
                      for field in FIELDS}
            node=dict(budget=b,predictor=m,queries=sum(r["conditions"] for r in part),
                      eligible_panels=sum(r["conditions"]>1 for r in part),**values)
            points.append(node)
            curve.append(node)
        assert grid[0]==0 and len(grid)==len(set(grid)) and np.all(np.diff(grid)>0)
        for s in STAGES:
            item=dict(stage=s,predictor=m)
            for name in FIELDS:
                y=[r[name] for r in curve]
                if s=="auc":
                    a=np.asarray(y,dtype=float)
                    item[name]=(None if None in y else float(np.average((a[1:]+a[:-1])/2,weights=np.diff(grid))))
                else:
                    item[name]=y[0 if s=="zero" else -1]
            folds.append(item)
    return points,folds


def panel_maps():
    refs,points,folds={},{},{}
    for lookup,name,keys,count in (
        (refs,"panels",("id","fold","budget","panel","predictor"),11514),
        (points,"budgets",("id","fold","budget","predictor"),912),
        (folds,"folds",("id","fold","stage","predictor"),1206)):
        for row in load_tsv(name):
            index=tuple(row[x] for x in keys)
            assert index not in lookup
            lookup[index]=row
        assert len(lookup)==count
    return refs,points,folds


def preflight(archive, refs):
    counts=defaultdict(int)
    checks=[]
    meta={}
    for key,ids in IDS.items():
        for k in d.EXPECTED[key]:
            fold=d.make_fold(key,k)
            metric=archive[ids[0],k]
            reps={}
            raw=evaluate(key,k,metric,fold.control,reps,True)
            points,folds=aggregate(raw,fold.budgets)
            for i in ids:
                err=0.
                for collection,lookup,axes,label in zip((raw,points,folds),refs,
                        (("budget","panel","predictor"),("budget","predictor"),("stage","predictor")),
                        ("panels","budgets","folds"),strict=True):
                    for node in collection:
                        if node["predictor"]=="model":
                            continue
                        idx=(f"F{i}",str(k),*(str(node[axis]) for axis in axes))
                        expected=lookup[idx]
                        for name,val in node.items():
                            if name not in axes:
                                err=max(err,same(val,expected[name],(label,idx,name)))
                        counts[label]+=1
                checks.append(dict(id=f"F{i}",key=key,fold=k,reference_check="PASS",max_abs_error=err))
            meta[key,k]=dict(reps=reps,manifest=fold.manifest,shape=fold.control.shape,budgets=fold.budgets)
            print("references PASS",key,k,flush=True)
    assert len(checks)==134 and dict(counts)==dict(panels=7676,budgets=608,folds=804), counts
    d.write_table(DEST/"checks.csv",checks)
    return meta,dict(counts),max(x["max_abs_error"] for x in checks)


def completed(key,k,method,rep,meta):
    parent=(d.P/"runs"/f"run{rep}" if METHODS[method]>1 else HERE.parent/"additional/runs")
    folder=parent/method/key/str(k)
    run,old=d.read(folder/"run.json"),d.read(folder/"metrics.json")
    for row in (run,old):
        assert (row["method"],row["key"],row["fold"])==(method,key,k),folder
    assert old["archive_control_check"]=="PASS" and old["metric"]=="budget_auc"
    assert meta["manifest"]==run["manifest_sha256"]
    assert run["pred_sha256"]==old["pred_sha256"]==d.sha(folder/"pred.npy")
    p=np.load(folder/"pred.npy",allow_pickle=False)
    assert p.shape==meta["shape"] and list(p.shape)==run["predicted_shape"] and np.isfinite(p).all()
    if key=="E_O10":
        _,_,load,_=d.donors.data(k)
        np.testing.assert_array_equal(p[:,0],load("test")[:,0])
    return run,old,p


def run_one(key,k,method,rep,meta,metric):
    run,old,p=completed(key,k,method,rep,meta)
    rows=evaluate(key,k,metric,p,meta["reps"])
    points,folds=aggregate(rows,meta["budgets"])
    maxerr=0.
    for m in PRED:
        role="affine" if m=="shifted" else m
        curve=[v["energy"] for v in points if v["predictor"]==m]
        auc,=[v["energy"] for v in folds if v["predictor"]==m and v["stage"]=="auc"]
        actual=np.array(curve+[auc])
        native=np.array(list(old["curves"][role])+[old["scores"][role]])
        # Same tolerance as scripts.specificity.score.aggregate. The original
        # O08 combination scorer corrects float32 residuals, the effect replay
        # promotes first. Preserve both scores and the numerical difference.
        np.testing.assert_allclose(actual,native,rtol=2e-5,atol=2e-7,err_msg=f"{key}/{k}/{method}/{rep}/{m}")
        maxerr=max(maxerr,float(np.max(abs(actual-native))))
    meta_row=dict(key=key,method=method,fold=k,replicate=rep,seed=run["seed"])
    audit=dict(**meta_row,manifest_sha256=meta["manifest"],pred_sha256=run["pred_sha256"],
               max_abs_energy_error=maxerr,check="PASS")
    return [[dict(**meta_row,**node) for node in part] for part in (rows,points,folds)],audit


def valid_mean(xs):
    xs=list(xs)
    if not xs or all(x is None for x in xs):
        return None
    return mean(x for x in xs if x is not None)


def sd(xs):
    return stdev(xs) if len(xs)>1 else None


def summarize(seed_rows):
    folds=[]
    for key, method in ((k,m) for k in IDS for m in METHODS):
        for k in d.EXPECTED[key]:
            for stage in STAGES:
                for m in PRED:
                    group=seed_rows[key,method,k,stage,m]
                    assert len(group)==len({r["replicate"] for r in group})==METHODS[method]
                    row=dict(key=key,method=method,fold=k,stage=stage,predictor=m,n_seeds=len(group))
                    for name in FIELDS:
                        xs=[r[name] for r in group if r[name] is not None]
                        # A missing metric on any seed is not silently dropped.
                        row[name]=mean(xs) if len(xs)==len(group) else None
                        row[name+"_n_seeds"]=len(xs)
                    folds.append(row)
    summary=[]
    for (key,method,stage),group in score.grouped(folds,"key","method","stage").items():
        n=len(d.EXPECTED[key])
        item=dict(key=key,method=method,stage=stage,n=n,n_seeds=METHODS[method],
                  repeatability=valid_mean(x["repeatability"] for x in group))
        for name in score.METRICS:
            values={}
            for m in PRED:
                values[m]={r["fold"]:r[name] for r in group if r["predictor"]==m and r[name] is not None}
                xs=list(values[m].values())
                prefix=name+"_"+m
                item[prefix+"_n"]=len(xs)
                item[prefix]=valid_mean(xs)
                item[prefix+"_sd"]=sd(xs)
            for ref in ("shifted","control"):
                paired=sorted(set(values["model"])&set(values[ref]))
                diffs=[(values["model"][k]-values[ref][k])*(-1 if name in score.ERRORS else 1) for k in paired]
                prefix=name+"_gain_vs_"+ref
                item[prefix+"_n"]=len(diffs)
                item[prefix]=valid_mean(diffs)
                item[prefix+"_sd"]=sd(diffs)
                item[prefix+"_wins"]=sum(x>EPS for x in diffs) if diffs else None
                item[prefix+"_ties"]=sum(abs(x)<=EPS for x in diffs) if diffs else None
        assert item["wmse_model_n"]==n
        eligible=0 if key=="E_O04" else 7 if key in d.plates.SETS else n
        assert item["match_gain_vs_shifted_n"]==eligible
        summary.append(item)
    return folds,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references-only",action="store_true")
    opts=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    DEST.mkdir(parents=True,exist_ok=True)
    archive=inputs.rows()
    assert set(archive)=={(i,k) for key,ids in IDS.items() for i in ids for k in d.EXPECTED[key]}
    manifest,counts,max_ref=preflight(archive,panel_maps())
    print("All original controls verified",counts,max_ref,flush=True)
    if opts.references_only:
        return
    runs=[]
    out=[[],[],[]]
    for (key,k),meta in manifest.items():
        metric=archive[IDS[key][0],k]
        for method,n in METHODS.items():
            for rep in range(1,n+1):
                batch,record=run_one(key,k,method,rep,meta,metric)
                runs.append(record)
                for total,rows in zip(out,batch,strict=True):
                    total.extend(rows)
        print("scored",key,k,flush=True)
    assert len(runs)==392
    folds,summary=summarize(score.grouped(out[2],"key","method","fold","stage","predictor"))
    assert len(summary)==96
    wins=[]
    for stage in STAGES:
        for field in score.METRICS:
            col=field+"_gain_vs_shifted"
            data=[r[col] for r in summary if r["stage"]==stage and r[col] is not None]
            wins.append(dict(stage=stage,metric=field,eligible=len(data),wins=sum(x>EPS for x in data),
                             ties=sum(abs(x)<=EPS for x in data),losses=sum(x < -EPS for x in data)))
    for name,values in (("panels",out[0]),("budgets",out[1]),("seed_folds",out[2]),("folds",folds),
                        ("summary",summary),("runs",runs),("wins",wins)):
        d.write_table(DEST/(name+".csv"),values)
    d.write_json(DEST/"audit.json",dict(settings=32,eligible_match=28,fold_runs=len(runs),
           checks=counts,control_max_abs_error=max_ref,max_abs_energy_error=max(r["max_abs_energy_error"] for r in runs),
           source_files={str(f.name):d.sha(f) for f in [HERE,Path(d.__file__),Path(panels.__file__),
                      Path(inputs.__file__),Path(score.__file__),OLD/"panels.tsv",OLD/"folds.tsv",OLD/"budgets.tsv"]},
           note="Descriptive extension only. No new permutation tests. Original 21-test family unchanged. "
           "Average per-seed scores within fold, then weight folds equally. O04 has no pairs. "
           "Both O09 settings have 7 of 14 eligible plates and overlap. Undefined cosines are not imputed."))
    print("PASS",len(runs),"fold runs; 32 settings, 28 eligible for matching",flush=True)


if __name__=="__main__":
    main()

