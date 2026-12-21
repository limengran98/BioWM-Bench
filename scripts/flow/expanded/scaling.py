"""Fixed panel size/step experiment. The selector reads training-only inner summaries.

Run preflight once, then inner, predict and score for each method/size/panel.
Use the model environment for inner and predict, and the BioWM environment for
preflight, score and summarize. Scoring cannot alter the fixed grid or selector.
"""
import argparse
import csv
import gc
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from itertools import combinations
from pathlib import Path
from statistics import mean

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("DEVO_PRED_BATCH", "2048")
os.environ.setdefault("DEVO_FM_STEPS", "100")
import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
P = HERE.parent
SRC = P/"src" if (P/"src"/"pilot.py").is_file() else P
sys.path.insert(0, str(SRC))
import pilot
import combo
import donors

ROOT = HERE/"scaling"
GRID = {"small": (256, 1000), "medium": (512, 5000),
        "large": (1024, 10000), "extended": (1024, 30000)}
PANELS = {"B_O01": [480, 600], "B_O04": [5760, 7200], "E_O04": [1, 2, 3, 4, 5],
          "E_O08": [1, 2, 3], "E_O10": [1, 2, 3]}
METHODS = ("devo", "cellflow")
DESIGN = dict(version=1, sizes={k:list(v) for k,v in GRID.items()}, folds=PANELS, batch=128,
    selection="Minimum inner error separately per method and outer fold. Ties prefer smaller width, then fewer steps.",
    feature_scope="Frozen outer-training feature space. Feature selection precedes inner splitting. Inner scores are for tuning only.",
    inner_B="Last visible training snapshot. Use 32 draws and the original well balance.",
    inner_O04="Longest visible duration from fit. Two fit wells rotate as query and support, budgets 0/1.",
    inner_O08="One deterministic known-constituent training combination. Rotate three wells, budgets 0/1/2.",
    inner_O10="One deterministic training donor. Fixed support/query cytokine roles, budgets 0/4/8.",
    fixed_grid="All four configurations evaluated separately. O10 small has 1000 steps, not the prior 3600.",
    caveat="Exploratory extension after pilot results. The first three settings vary width and steps together.")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def freeze(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2), encoding="utf-8")
    if path.exists():
        temp.unlink()
        require(read(path)==obj, f"Fixed design or split changed at {path}")
    else:
        temp.replace(path)


def seed(key,k):
    return (20261123 if key=="E_O10" else pilot.SEED)+k


def ranked(items, token):
    return sorted(items, key=lambda name: hashlib.sha256(f"{token}|{name}".encode()).hexdigest())


def energy(y,p):
    require(y.shape==p.shape and np.isfinite(y).all() and np.isfinite(p).all(), "Invalid energy inputs")
    return max(0.,float(2*cdist(y,p).mean()-cdist(y,y).mean()-cdist(p,p).mean()))


def nested_b(key,k,rng):
    info,load,sha=pilot.read_fold(key,k)
    train=load("fit")
    times=info["train_minutes"]
    require(len(times)>=3 and times==sorted(set(times)) and times[-1]<k, "B prefix is not strictly historical")
    require(set(train)=={f"t{t}" for t in times}, "B time mismatch")
    visible,held=times[:-1],times[-1]
    scale=float(visible[-1])
    cov=lambda s,t: np.array([s/scale,t/scale],np.float32)
    pairs=[(train[f"t{s}"],train[f"t{t}"],cov(s,t)) for s,t in combinations(visible,2)]
    def draw(t):
        wells=np.split(train[f"t{t}"],2 if key=="B_O04" else 1)
        return np.concatenate([w[rng.choice(len(w),256//len(wells),replace=False)] for w in wells])
    x=np.stack([draw(visible[-1]) for _ in range(32)])
    y=draw(held)
    requests=[(x.reshape(-1,x.shape[-1]),cov(visible[-1],held))]
    def measure(pred):
        values=[energy(y,p) for p in pred[0].reshape(x.shape)]
        return float(np.mean(values)),values
    return pairs,requests,measure,dict(manifest=sha,train_minutes=visible,heldout_minute=held,draws=32)


def nested_o04(key,k,rng):
    info,load,sha=pilot.read_fold(key,k)
    train=load("fit")
    days=info["days_by_well"]
    require(set(info["fit"])==set(train) and all(days[w]!=k for w in train), "Pulse training split mismatch")
    held=max(days[w] for w in train)
    held_wells=sorted(w for w in train if days[w]==held)
    keep=[w for w in train if days[w]!=held]
    require(len(held_wells)==2 and not set(held_wells)&set(keep), "Expected two inner held-out Pulse wells")
    by_day={d:np.concatenate([train[w] for w in keep if days[w]==d]) for d in sorted({days[w] for w in keep})}
    scale=float(max(by_day))
    cov=lambda t:np.array([0,t/scale],np.float32)
    pairs=[(by_day[0],x,cov(t)) for t,x in by_day.items() if t]
    x=np.concatenate([train[w][rng.choice(len(train[w]),32,replace=False)] for w in keep if days[w]==0])
    def measure(pred):
        p=pred[0]
        vals=[]
        for q,s in (held_wells,held_wells[::-1]):
            shift=train[s].mean(0)-p.mean(0)
            vals.append([energy(train[q],np.maximum(0,p+b*shift)) for b in (0,1)])
        return float(np.mean(vals)),np.mean(vals,axis=0).tolist()
    return pairs,[(x,cov(held))],measure,dict(manifest=sha,train_wells=keep,heldout_wells=held_wells,
                                              heldout_days=held,budgets=[0,1])


def nested_o08(key,k,rng):
    # Unlike combo.data, this stage never opens outer query or support inputs.
    root=combo.DATA
    manifest=root/f"dataset-fold-{k}.json"
    ptr=read(manifest)
    path=root/f"fold-{k}.fit.npz"
    require(pilot.digest(root/"run-spec.json")==ptr["input_spec_sha256"] and
            pilot.digest(path)==ptr["matrix_sha256"][path.name],"O08 train checksum mismatch")
    with np.load(path,allow_pickle=False) as z:
        x,labels,wells=z["expression"],z["conditions"].astype(str),z["wells"].astype(str)
    require(labels.ndim==wells.ndim==1 and len(x)==len(labels)==len(wells),"Invalid O08 training rows")
    require(not set(labels)&set(read(root/"run-spec.json")["folds"][str(k)]["all_heldout_combinations"]),
            "Unseen O08 arm entered training")
    tags=set(labels)-{"DMSO"}
    candidates=[]
    for tag in sorted(tags):
        if len(tag.split("+"))!=2 or len(set(wells[labels==tag]))<3:
            continue
        if set(tag.split("+"))<=set("+".join(sorted(tags-{tag})).split("+")):
            candidates.append(tag)
    require(candidates,"No eligible training-only known-constituent O08 combination")
    held=ranked(candidates,f"O08-{k}")[0]
    arms=sorted(tags-{held})
    vocab=sorted(set("+".join(arms).split("+")))
    def cov(t):
        return np.r_[0,1,combo.encode([t],vocab)[0]].astype("f")
    val_wells=sorted(set(wells[labels==held]))[:3]
    by_well=[x[(labels==held)&(wells==w)] for w in val_wells]
    control=rng.permutation(np.flatnonzero(labels=="DMSO"))
    n=min(64,len(control)//4,*(len(v) for v in by_well))
    require(n>1,"O08 inner split lacks control or held-out cells")
    source=x[control[:3*n]]
    y=[v[rng.choice(len(v),n,replace=False)] for v in by_well]
    vehicle=x[control[3*n:]]
    pairs=[(vehicle,x[labels==tag],cov(tag)) for tag in arms]
    def measure(pred):
        pp=np.split(pred[0],3)
        vals=[]
        for q in range(3):
            s=[i for i in range(3) if i!=q]
            shifts=[(y[i]-pp[i]).mean(0) for i in s]
            vals.append([energy(y[q],pp[q]+(np.mean(shifts[:b],axis=0) if b else 0.0)) for b in (0,1,2)])
        a,b,c=np.mean(vals,axis=0).tolist()
        return (a+2*b+c)/4,[a,b,c]
    return pairs,[(source,cov(held))],measure,dict(manifest=pilot.digest(manifest),train_conditions=arms,
        heldout_combination=held,heldout_wells=val_wells,cells_per_well=n,budgets=[0,1,2],
        heldout_control_indices=control[:3*n].tolist(),eligible_combinations=len(candidates))


def nested_o10(key,k,rng):
    spec,fold,load,sha=donors.data(k)
    data=load("fit")
    ids=fold["training_donors"]
    held=ranked(range(len(ids)),f"O10-{k}")[0]
    train=np.delete(data,held,axis=0)
    y=data[held]
    require(len(set(ids))==len(ids)==len(data) and len(train)>0,"Invalid O10 donors")
    n=len(spec["conditions"])-1
    cov=np.column_stack([np.zeros(n),np.ones(n),np.eye(n)]).astype("f")
    pairs=[(row[0],row[i+1],c) for row in train for i,c in enumerate(cov)]
    requests=[(y[0],c) for c in cov]
    query=spec["query_condition_indices"]
    support=spec["support_condition_indices"]
    def measure(pred):
        estimates=np.stack([y[0],*pred])
        curve=[]
        for b in (0,4,8):
            ix=support[:b]
            shift=(y[ix]-estimates[ix]).mean(axis=(0,1)) if b else 0.
            curve.append(mean(energy(y[q],np.maximum(0,estimates[q]+shift)) for q in query))
        return (curve[0]+2*curve[1]+curve[2])/4,curve
    return pairs,requests,measure,dict(manifest=sha,training_donors=[v for i,v in enumerate(ids) if i!=held],
                 heldout_donor=ids[held],support_indices=support,query_indices=query,budgets=[0,4,8])


def nested(key,k):
    inner_seed=seed(key,k)+1000000
    rng=np.random.default_rng(inner_seed)
    fn={"E_O04":nested_o04,"E_O08":nested_o08,"E_O10":nested_o10}.get(key,nested_b)
    pairs,requests,measure,plan=fn(key,k,rng)
    plan.update(key=key,outer_fold=k,seed=inner_seed,groups=len(pairs),
                rows=[len(x) for x,c in requests],feature_scope=DESIGN["feature_scope"])
    freeze(ROOT/"design"/key/f"{k}.json",plan)
    return pairs,requests,measure,plan


def model_dir(method,key,k,size):
    return ROOT/method/key/str(k)/size


def advisory(a,k,out):
    out.mkdir(exist_ok=True,parents=True)
    spec=ROOT/"design"/a.key/f"{k}.json"
    if (out/"validation.json").is_file():
        audit_inner(a.method,a.key,k,a.size)
        return
    start=time.monotonic()
    pairs,requests,measure,plan=nested(a.key,k)
    adapter=importlib.import_module(a.method+"_adapter")
    f=adapter.fit(pairs,a.steps,a.batch,plan["seed"],a.width,out)
    fitted=time.monotonic()
    values=[]
    for i,(x,c) in enumerate(requests,1):
        result=f(x,c)
        require(result.shape==x.shape and np.isfinite(result).all(),f"Invalid inner prediction at {i}")
        values.append(result)
        if i%15==0: print("validation predictions",i,len(requests),flush=True)
    score,details=measure(values)
    require(np.isfinite(score),"Validation error is nonfinite")
    np.save(out/"pred.npy",np.stack(values),allow_pickle=False)
    record=dict(method=a.method,key=a.key,outer_fold=k,size=a.size,width=a.width,steps=a.steps,batch=128,
                seed=plan["seed"],error=score,draws_or_curve=details,protocol_sha256=pilot.digest(spec),
                pred_sha256=pilot.digest(out/"pred.npy"),adapter_sha256=pilot.digest(Path(adapter.__file__)),
                implementation_sha256=pilot.digest(Path(__file__)),training_seconds=fitted-start,
                wall_seconds=time.monotonic()-start)
    pilot.save(out/"validation.json",record)
    print("inner",a.method,a.key,k,a.size,score,flush=True)


def audit_inner(method,key,k,size):
    out=model_dir(method,key,k,size)/"inner"
    v=read(out/"validation.json")
    require((v["method"],v["key"],v["outer_fold"],v["size"],v["width"],v["steps"],v["batch"],v["seed"])==
             (method,key,k,size,*GRID[size],128,seed(key,k)+1000000) and np.isfinite(v["error"]),
             f"Validation metadata mismatch {out}")
    require(v["protocol_sha256"]==pilot.digest(ROOT/"design"/key/f"{k}.json") and
            v["adapter_sha256"]==pilot.digest(SRC/f"{method}_adapter.py") and
            v["pred_sha256"]==pilot.digest(out/"pred.npy"), f"Invalid validation artifacts {out}")
    return v


def outer_runner(key):
    return {"E_O08":combo,"E_O10":donors}.get(key,pilot)


def audit_outer(method,key,k,size,out):
    v=read(out/"run.json")
    require((v["method"],v["key"],v["fold"],v["width"],v["steps"],v["batch"],v["seed"])==
             (method,key,k,*GRID[size],128,seed(key,k)),f"Wrong fixed configuration {out}")
    require(v["pred_sha256"]==pilot.digest(out/"pred.npy") and
            v["runner_sha256"]==pilot.digest(Path(outer_runner(key).__file__)) and
            v["adapter_sha256"]==pilot.digest(SRC/f"{method}_adapter.py"),f"Outer artifact mismatch {out}")
    return v


def outer(a,k,out):
    out.mkdir(exist_ok=True,parents=True)
    if not (out/"run.json").exists():
        prior=P/"runs"/"run1"/a.method/a.key/str(k)
        if a.size=="small" and a.key!="E_O10" and (prior/"run.json").exists():
            audit_outer(a.method,a.key,k,a.size,prior)
            for name in ("pred.npy","weights.pt","cellflow_params.msgpack","train.jsonl","cellflow_train.json"):
                if (prior/name).exists(): shutil.copyfile(prior/name,out/name)
            pilot.save(out/"reused.json",dict(source=str(prior.relative_to(P)),sha256=pilot.digest(prior/"run.json")))
            pilot.save(out/"run.json",read(prior/"run.json"))
        else:
            mod=outer_runner(a.key)
            if mod==pilot: pilot.predict(a,a.key,k,out)
            else: mod.predict(a,k,out)
    audit_outer(a.method,a.key,k,a.size,out)


def score_outer(a,k,out):
    audit_outer(a.method,a.key,k,a.size,out)
    mod=outer_runner(a.key)
    if mod==pilot: pilot.evaluate(a,a.key,k,out)
    else: mod.score(a,k,out)


def select(method,key,k):
    # No outer results, predictions or evaluation files are accessed here.
    candidates={s:audit_inner(method,key,k,s) for s in GRID}
    chosen=min(GRID,key=lambda s:(candidates[s]["error"],*GRID[s]))
    item=dict(method=method,key=key,fold=k,selected=chosen,
              validation={s:v["error"] for s,v in candidates.items()},
              protocol_sha256=candidates[chosen]["protocol_sha256"],criterion=DESIGN["selection"])
    freeze(ROOT/method/key/str(k)/"selection.json",item)
    return item


def csv_rows(dest,rows):
    temp=dest.with_suffix(".partial")
    with temp.open("w",encoding="utf-8-sig",newline="") as fp:
        writer=csv.DictWriter(fp,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)


def summarize():
    choices={(m,key,k):select(m,key,k) for m in METHODS for key in PANELS for k in PANELS[key]}
    rows=[]
    summary=[]
    for method in METHODS:
        for key,folds in PANELS.items():
            panel=[]
            for k in folds:
                selected=choices[method,key,k]
                for size,(width,steps) in GRID.items():
                    out=model_dir(method,key,k,size)/"outer"
                    run=audit_outer(method,key,k,size,out)
                    report=read(out/"metrics.json")
                    require(report["archive_control_check"]=="PASS" and report["pred_sha256"]==run["pred_sha256"]
                            and (report["method"],report["key"],report["fold"])==(method,key,k),
                            f"Invalid outer scores {out}")
                    scores=report["scores"]
                    ref=scores["persistence" if key.startswith("B") else "control"]
                    panel.append(dict(method=method,key=key,fold=k,size=size,width=width,steps=steps,seed=run["seed"],
                        selected=int(size==selected["selected"]),inner_error=selected["validation"][size],
                        outer_error=scores["model"],matched=ref,affine=scores["affine"],
                        reused=int((out/"reused.json").exists()),outer_seconds=run["wall_seconds"]))
            for label in [*GRID,"inner_selected"]:
                sub=[r for r in panel if (r["selected"] if label=="inner_selected" else r["size"]==label)]
                require(len(sub)==len(folds),f"Incomplete panel {key}")
                summary.append(dict(method=method,key=key,configuration=label,folds=len(sub),
                    sizes=" ".join(r["size"] for r in sub),outer_error=mean(r["outer_error"] for r in sub),
                    matched=mean(r["matched"] for r in sub),affine=mean(r["affine"] for r in sub)))
            rows.extend(panel)
    csv_rows(ROOT/"folds.csv",rows)
    csv_rows(ROOT/"summary.csv",summary)
    print("verified outer configurations",len(rows),"inner selections",len(choices),flush=True)


def main():
    if not __debug__: raise RuntimeError("The archived evaluators require assertions enabled")
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["preflight","inner","predict","score","summarize"])
    p.add_argument("method",nargs="?",choices=METHODS)
    p.add_argument("size",nargs="?",choices=GRID)
    p.add_argument("key",nargs="?",choices=PANELS)
    p.add_argument("--fold",type=int)
    a=p.parse_args()
    freeze(ROOT/"design.json",DESIGN)
    if a.action=="summarize": return summarize()
    if a.action=="preflight":
        for key,folds in PANELS.items():
            for k in folds:
                _,req,measure,plan=nested(key,k)
                baseline,_=measure([x for x,c in req])
                print(key,k,plan["groups"],"groups, input-only inner error",round(baseline,6),flush=True)
        return
    if None in (a.key,a.size,a.method): p.error("method, size and panel are required")
    if a.fold is not None and a.fold not in PANELS[a.key]: p.error("Invalid fold")
    a.width,a.steps=GRID[a.size]
    a.batch=128
    for k in ([a.fold] if a.fold is not None else PANELS[a.key]):
        out=model_dir(a.method,a.key,k,a.size)
        print(a.action,a.method,a.size,a.key,k,flush=True)
        if a.action=="inner": advisory(a,k,out/"inner")
        elif a.action=="predict": outer(a,k,out/"outer")
        else: score_outer(a,k,out/"outer")
        gc.collect()


if __name__=="__main__":
    main()
