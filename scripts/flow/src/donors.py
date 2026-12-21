"""O10 donor extension. Only training arrays, PBS controls and condition IDs reach fit/predict."""
import argparse
import csv
import gc
import importlib
import json
from pathlib import Path
import time
import numpy as np
from pilot import HOME, REF, RUN, digest, save

DATA = RUN/"O10/b-controlled-donor-v1"


def data(k):
    descriptor = DATA/f"dataset-fold-{k}.json"
    pointer = json.loads(descriptor.read_text())
    assert pointer["fold"]==k and digest(DATA/"run-spec.json")==pointer["input_spec_sha256"]
    spec = json.loads((DATA/"run-spec.json").read_text())
    assert (spec["source"],spec["task"],spec["variant"])==("O10","B","controlled_heldout_donor")
    assert spec["conditions"][0]=="PBS" and spec["eligible_support_budgets"]==[0,4,8]
    fold, = (f for f in spec["folds"] if f["fold"]==k)
    assert not set(fold["training_donors"]) & set(fold["query_donors"])
    assert sorted(spec["query_condition_indices"]+spec["support_condition_indices"])==list(range(1,len(spec["conditions"])))
    def load(role):
        f = DATA/f"fold-{k}.{role}.npz"
        assert digest(f)==fold["matrix_sha256"][role]
        with np.load(f,allow_pickle=False) as z:
            result = z["expression"]
        n = len(fold["training_donors" if role=="fit" else "query_donors"])
        assert result.shape==(n,len(spec["conditions"]),32,128) and np.isfinite(result).all()
        return result
    return spec, fold, load, digest(descriptor)


def predict(a,k,out):
    start=time.monotonic()
    spec, fold, load, sha = data(k)
    training = load("fit")
    n = len(spec["conditions"])-1
    # O10 observes a control at the same endpoint. 0/1 denote assay stages, not elapsed time.
    cov = np.column_stack((np.zeros(n),np.ones(n),np.eye(n))).astype(np.float32)
    groups = [(donor[0],donor[i+1],c) for donor in training for i,c in enumerate(cov)]
    seed=spec["seed"]+k
    print("fit",a.method,k,len(groups),"donor-condition pairs",flush=True)
    adapter=importlib.import_module(a.method+"_adapter")
    f=adapter.fit(groups,a.steps,a.batch,seed,a.width,out)
    fit_end=time.monotonic()
    controls=load("test")[:,0].copy()
    y=np.empty((len(controls),n+1,32,128),np.float32)
    y[:,0]=controls
    for i,c in enumerate(cov,1):
        y[:,i]=f(controls.reshape(-1,128),c).reshape(controls.shape)
        if i==1 or i%15==0:
            print(k,i,"of",n,"conditions",round(time.monotonic()-fit_end,1),"s",flush=True)
    assert np.isfinite(y).all()
    np.save(out/"pred.npy",y,allow_pickle=False)
    stats=dict(method=a.method,fold=k,key="E_O10",seed=seed,batch=a.batch,width=a.width,
               steps=a.steps,groups=len(groups),predicted_shape=list(y.shape),
               negative_fraction=float((y[:,1:]<0).mean()),training_seconds=fit_end-start,
               predict_seconds=time.monotonic()-fit_end,wall_seconds=time.monotonic()-start,
               pred_sha256=digest(out/"pred.npy"),manifest_sha256=sha,
               adapter_sha256=digest(Path(adapter.__file__)),runner_sha256=digest(Path(__file__)))
    if a.method=="devo":
        stats["backend"]=f.stats
    else:
        import jax
        stats["backend"]=json.loads((out/"cellflow_train.json").read_text())
        stats["backend"]["peak_gpu_mib"]=jax.devices("gpu")[0].memory_stats()["peak_bytes_in_use"]/2**20
    save(out/"run.json",stats)
    print("predicted",k,round(stats["wall_seconds"],1),"s",flush=True)


def score(a,k,out):
    from biowm import o10_cpa as scorer, o10_benchmark
    spec, fold, load, sha = data(k)
    _,_,_,checked=o10_benchmark.adapter().load_fold(DATA/f"dataset-fold-{k}.json")
    assert fold==checked
    stat=json.loads((out/"run.json").read_text())
    assert digest(out/"pred.npy")==stat["pred_sha256"] and sha==stat["manifest_sha256"]
    train,test=load("fit"),load("test")
    y=np.load(out/"pred.npy",allow_pickle=False)
    assert y.shape==test.shape and np.isfinite(y).all()
    np.testing.assert_array_equal(y[:,0],test[:,0])
    ctrl=np.broadcast_to(test[:,:1],test.shape)
    shift=(train-train[:,:1]).mean(axis=(0,2))
    mu=train[:,1:].mean(axis=(0,1,2))
    curves, scores, donors={},{},{}
    for name,values in dict(model=y,control=ctrl,affine=ctrl+shift[None,:,None,:]).items():
        # The official CPA scorer takes an arbitrary prediction array. Relabel the returned method key.
        rows=[scorer.score_donor(p,t,mu,spec)[scorer.METHOD] for p,t in zip(values,test,strict=True)]
        donors[name]=[r["budget_auc"] for r in rows]
        scores[name]=float(np.mean(donors[name]))
        curves[name]=np.mean([[q["score"] for q in r["curve"]] for r in rows],axis=0).tolist()
    with (REF/"transfer_O10.csv").open() as fp:
        ref={r["control"]:r for r in csv.DictReader(fp) if int(r["fold"])==k}
    for name in ("control","affine"):
        np.testing.assert_allclose(scores[name],float(ref[name]["auc"]),rtol=2e-6,atol=1e-8)
        np.testing.assert_allclose(curves[name],np.fromstring(ref[name]["energies"],sep=" "),rtol=2e-6)
    save(out/"metrics.json",dict(method=a.method,key="E_O10",fold=k,metric="budget_auc",scores=scores,
                                 curves=curves,donors=donors,archive_control_check="PASS",pred_sha256=stat["pred_sha256"]))
    print("scored",k,scores,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["predict","score"])
    parser.add_argument("method",choices=["devo","cellflow"])
    parser.add_argument("tag")
    parser.add_argument("key",choices=["E_O10"])
    parser.add_argument("--fold",type=int,choices=[1,2,3])
    parser.add_argument("--steps",type=int,default=1000)
    parser.add_argument("--batch",type=int,default=128)
    parser.add_argument("--width",type=int,default=256)
    a=parser.parse_args()
    assert a.tag.replace("_","").isalnum()
    for k in ([a.fold] if a.fold else [1,2,3]):
        out=HOME/"runs"/a.tag/a.method/a.key/str(k)
        if a.action=="predict":
            if (out/"run.json").exists():
                prev=json.loads((out/"run.json").read_text())
                assert all(prev[n]==getattr(a,n) for n in ("method","steps","batch","width"))
                assert digest(out/"pred.npy")==prev["pred_sha256"]
                continue
            out.mkdir(parents=True,exist_ok=True)
            predict(a,k,out)
            gc.collect()
        else:
            score(a,k,out)
