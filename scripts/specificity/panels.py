"""Rebuild each score at the original support budgets before any aggregation."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from .inputs import pooled, donors, tahoe, doc, npz, cache, verify


@dataclass
class Query:
    context: str
    label: str
    truth: np.ndarray
    control: np.ndarray
    predictions: dict


def perturbations(i,f,root,pred):
    from scripts.reconstruction.transfer import shift_function
    s=1 if i<=218 else 2
    _,fit,inputs,truth=pooled(root,f,s)
    key="conditions" if i>=227 else "targets"
    setting="combo" if i>=227 else "known" if i in (221,224) else "novel"
    shift=shift_function(fit,key,setting)
    labels=inputs["query"][key]
    def candidates(k):
        ctrl=inputs[k]["controls"].astype(float)
        return dict(model=pred[k].astype(float),control=ctrl,shifted=ctrl+shift(inputs[k][key]))
    estimates=candidates("query")
    residuals=defaultdict(list)
    for b in range(s+1):
        if b:
            role=f"support-{b}"
            for method,p in candidates(role).items():
                for tag in set(labels):
                    keep=inputs[role][key]==tag
                    assert keep.any()
                    residuals[method,tag].append((truth[role][keep]-p[keep]).mean(0))
        queries=[]
        for tag in sorted(set(labels)):
            take=labels==tag
            values={m:v[take]+(np.mean(residuals[m,tag],axis=0) if b else 0) for m,v in estimates.items()}
            queries.append(Query("pool",str(tag),truth["query"][take].astype(float),estimates["control"][take],values))
        yield b,queries


def duration(f,root,pred):
    from biowm.o02_benchmark import SEED
    spec=doc(root/"run-spec.json")["folds"][str(f)]
    ptr=doc(root/f"dataset-fold-{f}.json")
    def get(role):
        p=root/f"fold-{f}.{role}.npz"
        verify(p,ptr["arrays"][p.name])
        return npz(p)
    train=get("fit")
    days=spec["days_by_well"]
    rng=np.random.default_rng(SEED+f)
    ctrl=np.concatenate([v[rng.choice(len(v),32,replace=False)] for k,v in train.items() if not days[k]])
    base=np.concatenate([v for k,v in train.items() if not days[k]]).mean(0)
    x=np.array([days[k] for k in train],dtype=float)
    y=np.stack([v.mean(0)-base for v in train.values()])
    estimates=dict(model=pred["query"],control=ctrl,shifted=ctrl+f*(x@y)/(x@x))
    truth=get("withheld")
    for b in (0,1,2):
        queries=[]
        for q,s in spec["support_by_query"].items():
            vals={}
            for name,v in estimates.items():
                corr=np.mean([truth[k].mean(0)-v.mean(0) for k in s[:b]],axis=0) if b else 0.
                vals[name]=np.maximum(0,v+corr).astype(float)
            queries.append(Query(q,str(f),truth[q].astype(float),ctrl.astype(float),vals))
        yield b,queries


def plates(f,metric,pred):
    spec,a=tahoe(metric,f)
    ctrl=a["query_controls"].astype(float)
    vehicle=a["support_controls"].astype(float)
    shift=(a["fit"].astype(float)-a["vehicle"].astype(float)).mean(1,keepdims=True)
    query=dict(model=pred["query"].astype(float),control=ctrl,shifted=ctrl+shift)
    support=dict(model=pred["support"].astype(float),control=vehicle,shifted=vehicle+shift)
    for b in (0,1):
        queries=[]
        for j,g in enumerate(spec["groups"]):
            values={m:v[j]+b*(a["support"][j]-support[m][j]).mean(0) for m,v in query.items()}
            queries.append(Query(g["cell_line"],str(g["condition"]),a["query"][j].astype(float),ctrl[j],values))
        yield b,queries


def donor_panels(f,root,pred):
    spec,train,test=donors(root,f)
    shift=(train-train[:,:1]).mean(axis=(0,2))
    for b in spec["eligible_support_budgets"]:
        queries=[]
        idx=spec["support_condition_indices"][:b]
        for j,y in enumerate(test):
            ctrl=np.broadcast_to(y[0],y.shape)
            estimates=dict(model=pred["query"][j],control=ctrl,shifted=ctrl+shift[:,None,:])
            vals={}
            for m,v in estimates.items():
                correction=(y[idx]-v[idx]).mean(axis=(0,1)) if b else 0.
                vals[m]=np.maximum(0,v+correction)
            for k in spec["query_condition_indices"]:
                queries.append(Query(str(j),str(k),y[k].astype(float),ctrl[k].astype(float),
                                     {m:v[k].astype(float) for m,v in vals.items()}))
        yield b,queries


def panels(i,f,metric):
    predictions=npz(cache(i,f))
    root=metric.parent.parent
    if i>=233: return donor_panels(f,root,predictions)
    if i>=229: return plates(f,metric,predictions)
    if i in (219,220): return duration(f,root,predictions)
    return perturbations(i,f,root,predictions)
