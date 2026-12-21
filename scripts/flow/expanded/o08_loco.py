"""Exhaustive leave-one-combination-out training. No treatment test outcomes read here."""
import argparse
import gc
import importlib
import json
from pathlib import Path
import sys
import time
import numpy as np

X=Path(__file__).resolve().parent
ROOT=X/"o08_loco"
sys.path.insert(0,str(X.parent/"src"))
import combo
from pilot import digest,save,SEED

def read(path):
    return json.loads(path.read_text())

def data(k):
    manifest=ROOT/f"dataset-fold-{k}.json"
    ptr=read(manifest)
    spec=ROOT/"run-spec.json"
    assert digest(spec)==ptr["input_spec_sha256"]
    fold=read(spec)["folds"][str(k)]
    def load(role):
        f=ROOT/f"fold-{k}.{role}.npz"
        assert digest(f)==ptr["matrix_sha256"][f.name]
        with np.load(f,allow_pickle=False) as z: return dict(z)
    fit=load("fit")
    x,t=fit["expression"],fit["conditions"]
    tags=set(t)-{"DMSO"}
    vocab=sorted(set("+".join(sorted(tags)).split("+")))
    held=fold["combination"]
    assert len(tags)==30 and held not in tags and "DMSO" in t
    assert x.shape==(len(t),256) and np.isfinite(x).all()
    assert set(held.split("+"))-set(vocab)==set(fold["unseen_constituents"])
    panels=[load(role+"-inputs") for role in combo.ROLES]
    used=set(fold["training_cell_ids"])
    for role,p in zip(combo.ROLES,panels,strict=True):
        ids=fold["evaluation_points"][role]
        assert not used.intersection(ids["cell_ids"]+ids["controls"])
        assert set(p["conditions"])=={held} and p["controls"].shape==(len(p["conditions"]),256)
        assert np.isfinite(p["controls"]).all()
    assert len(set().union(*(set(p["wells"]) for p in panels)))==3
    return fit,vocab,panels,load,digest(manifest)

def model(k,rep,method):
    out=ROOT/"runs"/f"run{rep}"/method/str(k)
    out.mkdir(exist_ok=True,parents=True)
    fit,vocab,panels,_,sha=data(k)
    seed=SEED+k+100000*(rep-1)
    deep=method in ("devo","cellflow")
    module=importlib.import_module(method+"_adapter" if deep else "additional")
    cksum=digest(Path(module.__file__))
    held=str(panels[0]["conditions"][0])
    absent=sorted(set(held.split("+"))-set(vocab))
    assert len(absent)<=1
    expected=dict(method=method,key="E_O08",fold=k,seed=seed,replicate=rep,manifest_sha256=sha,
        adapter_sha256=cksum,runner_sha256=digest(Path(__file__)),vocabulary=vocab,combination=held,
        omitted_constituents=absent,stratum="one_unseen" if absent else "two_seen")
    if (out/"run.json").exists():
        meta=read(out/"run.json")
        assert all(meta[key]==value for key,value in expected.items()) and meta["pred_sha256"]==digest(out/"pred.npy")
        return
    start=time.monotonic()
    x,t=fit["expression"],fit["conditions"]
    vehicle=x[t=="DMSO"]
    def cov(tag):
        return np.r_[0,1,combo.encode([tag],vocab)[0]].astype("f")
    groups=[(vehicle,x[t==name],cov(name)) for name in sorted(set(t)-{"DMSO"})]
    lens=[len(p["controls"]) for p in panels]
    print("train",method,rep,k,held,expected["stratum"],len(groups),flush=True)
    if deep:
        f=module.fit(groups,1000,128,seed,256,out)
    else:
        f=module.fit_model(method,"E_O08",groups,seed,lambda x,c:lens)
    fit_end=time.monotonic()
    inputs=np.concatenate([p["controls"] for p in panels])
    pred=np.asarray(f(inputs,cov(held)),dtype=np.float32)
    assert pred.shape==inputs.shape and np.isfinite(pred).all()
    np.save(out/"pred.npy",pred,allow_pickle=False)
    stats=f.stats if method!="cellflow" else read(out/"cellflow_train.json")
    assert stats["seed"]==seed
    if deep:
        assert (out/("weights.pt" if method=="devo" else "cellflow_params.msgpack")).stat().st_size>0
    save(out/"run.json",dict(**expected,backend=stats,pred_sha256=digest(out/"pred.npy"),
        predicted_shape=list(pred.shape),groups=len(groups),width=256 if deep else None,
        steps=1000 if deep else None,batch=128 if deep else None,training_seconds=fit_end-start,
        wall_seconds=time.monotonic()-start,negative_fraction=float((pred<0).mean())))
    print("verified prediction",method,rep,k,round(time.monotonic()-start,2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("method",choices=["devo","cellflow","extratrees","rbf_krr","preflight"])
    p.add_argument("rep",type=int,nargs="?",default=1,choices=range(1,4))
    p.add_argument("--start",type=int,default=1)
    p.add_argument("--end",type=int,default=25)
    a=p.parse_args()
    assert __debug__ and 1<=a.start<=a.end<=25
    assert a.rep==1 or a.method in ("devo","cellflow")
    for k in range(a.start,a.end+1):
        if a.method=="preflight":
            fit,vocab,panels,_,sha=data(k)
            print("verified design",k,panels[0]["conditions"][0],len(vocab),len(fit["expression"]))
        else:
            model(k,a.rep,a.method)
        gc.collect()
