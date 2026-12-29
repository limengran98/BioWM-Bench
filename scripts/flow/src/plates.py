"""Tahoe Task E. Keep all-eligible and fixed-size panels separate."""
import argparse
import csv
import gc
import importlib
import json
from pathlib import Path
import time
import numpy as np
from pilot import HOME, REF, RUN, SEED, digest, save

SETS = {
    "E_O09known": ("known", "known_condition_plate_pilot_v1", "F230 F232"),
    "E_O09all": ("all-eligible", "known_condition_plate_all_eligible_v1", "F229 F231"),
}


def files(key,k):
    panel, variant, _ = SETS[key]
    desc = RUN/f"O09/b13-state-{panel}-plate-v1/fold-{k}.json"
    ptr = json.loads(desc.read_text())
    directory = Path(ptr["reference_fold_inputs"])
    vehicles = Path(ptr["fit_vehicle_matrix"])
    ref = directory/"run-spec.json"
    assert digest(ref)==ptr["reference_fold_sha256"]
    spec=json.loads(ref.read_text())
    assert (spec["source"],spec["task"],spec["variant"])==("O09","B",variant)
    assert spec["query_plate"]==ptr["plate"]==f"plate{k}"
    assert spec["budgets"]==[0,1] and spec["query_plate"]!=spec["support_plate"]
    assert all(g["fit_plate"] not in {spec["query_plate"],spec["support_plate"]} for g in spec["groups"])
    assert digest(vehicles)==ptr["fit_vehicle_sha256"]
    matrix=directory/"inputs.npz"
    assert digest(matrix)==spec["input_sha256"]
    n=len(spec["groups"])
    assert n in ((16,) if panel=="known" else (48,96))
    def load(*roles):
        with np.load(matrix,allow_pickle=False) as z:
            arr=[np.stack([z[f"{i}_{r}"] for i in range(n)]) for r in roles]
        assert all(a.shape==(n,32,128) and np.isfinite(a).all() for a in arr)
        return [a.astype(np.float64) for a in arr]
    with np.load(vehicles,allow_pickle=False) as z:
        ctrl=z["vehicle"].astype(np.float64)
    assert ctrl.shape==(n,32,128) and np.isfinite(ctrl).all()
    return desc,spec,ctrl,load


def predict(a,k,out):
    start=time.monotonic()
    desc,spec,ctrl,load=files(a.key,k)
    target,qc,sc=load("fit","query_controls","support_controls")
    labels=[json.dumps(g["condition"],sort_keys=True) for g in spec["groups"]]
    vocab=sorted(set(labels))
    codes=np.column_stack([np.zeros(len(vocab)),np.ones(len(vocab)),np.eye(len(vocab))]).astype(np.float32)
    index=np.array([vocab.index(s) for s in labels])
    pairs=[(x,y,codes[t]) for x,y,t in zip(ctrl,target,index,strict=True)]
    adapter=importlib.import_module(a.method+"_adapter")
    seed=SEED+k
    print("fit",a.method,a.key,k,len(pairs),"groups",len(vocab),"conditions",flush=True)
    f=adapter.fit(pairs,a.steps,a.batch,seed,a.width,out)
    fit_end=time.monotonic()
    # Batch rows with identical drug/dose labels. Group and split order are restored before scoring.
    controls=np.stack((qc,sc),axis=1)
    pred=np.empty_like(controls,dtype=np.float32)
    for j,c in enumerate(codes):
        x=controls[index==j]
        pred[index==j]=f(x.reshape(-1,128),c).reshape(x.shape)
    assert np.isfinite(pred).all()
    np.save(out/"pred.npy",pred,allow_pickle=False)
    record=dict(method=a.method,key=a.key,fold=k,steps=a.steps,batch=a.batch,seed=seed,width=a.width,
                groups=len(pairs),n_conditions=len(vocab),predicted_shape=list(pred.shape),
                manifest_sha256=digest(desc),pred_sha256=digest(out/"pred.npy"),
                adapter_sha256=digest(Path(adapter.__file__)),runner_sha256=digest(Path(__file__)),
                training_seconds=fit_end-start,predict_seconds=time.monotonic()-fit_end,
                wall_seconds=time.monotonic()-start,negative_fraction=float((pred<0).mean()),
                vocabulary=vocab,budgets=[0,1],role_order=["query","support"])
    if a.method=="devo": record["backend"]=f.stats
    else:
        import jax
        record["backend"]=json.loads((out/"cellflow_train.json").read_text())
        record["backend"]["peak_gpu_mib"]=jax.devices("gpu")[0].memory_stats()["peak_bytes_in_use"]/2**20
    save(out/"run.json",record)
    print("predicted",a.key,k,round(record["wall_seconds"],2),flush=True)


def score(a,k,out):
    from biowm.o09_adapter import TahoePlateB
    from biowm.o02_benchmark import population_distance as energy
    from biowm.metrics import budget_auc
    desc,spec,ctrl,load=files(a.key,k)
    _,_,checked,_,_=TahoePlateB.load_fold(desc,variant=SETS[a.key][1])
    assert checked==spec
    stat=json.loads((out/"run.json").read_text())
    assert stat["manifest_sha256"]==digest(desc) and stat["pred_sha256"]==digest(out/"pred.npy")
    assert (stat["method"],stat["key"],stat["fold"])==(a.method,a.key,k)
    p=np.load(out/"pred.npy",allow_pickle=False).astype(float)
    assert p.shape==(len(ctrl),2,32,128) and np.isfinite(p).all()
    fit,qc,sc,y,s=load("fit","query_controls","support_controls","query","support")
    delta=(fit-ctrl).mean(axis=1,keepdims=True)
    preds={"model":(p[:,0],p[:,1]),"control":(qc,sc),"affine":(qc+delta,sc+delta)}
    scores,curves,per_group={},{},{}
    for name,(query,support) in preds.items():
        correction=(s-support).mean(1,keepdims=True)
        per_group[name]=[[energy(x,h) for x,h in zip(y,est,strict=True)]
                         for est in (query,query+correction)]
        curves[name]=np.mean(per_group[name],axis=1).tolist()
        scores[name]=budget_auc(list(enumerate(curves[name])),max_budget=1)
    with (REF/"transfer_O09.csv").open() as fp:
        ref={r["control"]:r for r in csv.DictReader(fp) if int(r["fold"])==k and r["ids"]==SETS[a.key][2]}
    for name in ("control","affine"):
        np.testing.assert_allclose(scores[name],float(ref[name]["auc"]),rtol=2e-6,atol=1e-8)
        np.testing.assert_allclose(curves[name],np.fromstring(ref[name]["energies"],sep=" "),rtol=2e-6)
    save(out/"metrics.json",dict(method=a.method,key=a.key,fold=k,metric="budget_auc",scores=scores,
             curves=curves,per_group=per_group,archive_control_check="PASS",pred_sha256=stat["pred_sha256"]))
    print("scored",a.key,k,scores,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["predict","score"])
    p.add_argument("method",choices=["devo","cellflow"])
    p.add_argument("tag")
    p.add_argument("key",choices=SETS)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--fold",type=int,choices=range(1,15))
    a=p.parse_args()
    assert a.tag.replace("_","").isalnum()
    for k in ([a.fold] if a.fold else range(1,15)):
        out=HOME/"runs"/a.tag/a.method/a.key/str(k)
        if a.action=="predict":
            if (out/"run.json").exists():
                prev=json.loads((out/"run.json").read_text())
                assert all(prev[n]==getattr(a,n) for n in ("method","key","steps","width","batch"))
                assert digest(out/"pred.npy")==prev["pred_sha256"]
                continue
            out.mkdir(parents=True,exist_ok=True)
            predict(a,k,out)
            gc.collect()
        else:
            score(a,k,out)
