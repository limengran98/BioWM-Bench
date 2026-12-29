"""M04 numerical imaging features. Cross-modality test using frozen global training scales."""
import argparse
import csv
import gc
import importlib
import json
from pathlib import Path
import time
import numpy as np
from pilot import HOME, REF, RUN, SEED, digest, save

PATH=RUN/"M04/a2-well-clock-v1/dataset.json"
CACHE=HOME/"visible_m04"


def data(k):
    from biowm import m04_population as pop
    def read(role):
        return list(pop.adapter().examples(PATH,"A2",pop.VARIANT,role,fold=str(k)))
    train,scale,_=pop.standardize(read("train"))
    trials=[]
    for i,(req,ob) in enumerate(read("test")):
        rng=np.random.default_rng(SEED+k+i)
        x=req.observations[0].values/scale
        n=pop.SCORED_CELLS
        x=x[rng.choice(len(x),n,replace=len(x)<n)]
        trials.append((x,pop.elapsed_hours(req),ob,rng))
    return train,scale,trials


def prepare(k):
    train,scale,trials=data(k)
    # Only the inputs and time requests from held-out wells are exported.
    x,y,t=zip(*train)
    arrays=dict(source=np.concatenate(x),target=np.concatenate(y),
                src_sizes=[len(a) for a in x],dst_sizes=[len(a) for a in y],
                t=t,scale=scale,initial=np.stack([row[0] for row in trials]),
                requested=[row[1] for row in trials],manifest=digest(PATH))
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE/f"{k}.npz",**arrays)
    print(k,"train",len(train),"test",len(trials),flush=True)


def predict(a,k,out):
    start=time.monotonic()
    with np.load(CACHE/f"{k}.npz",allow_pickle=False) as z: d=dict(z)
    assert str(d["manifest"])==digest(PATH)
    x=np.split(d["source"],np.cumsum(d["src_sizes"])[:-1])
    y=np.split(d["target"],np.cumsum(d["dst_sizes"])[:-1])
    scale=float(max(d["t"]))
    def cond(t): return np.array([0,t/scale],np.float32)
    pairs=[(src,dst,cond(t)) for src,dst,t in zip(x,y,d["t"],strict=True)]
    adapter=importlib.import_module(a.method+"_adapter")
    print("fit",a.method,k,len(pairs),"time pairs",flush=True)
    f=adapter.fit(pairs,a.steps,a.batch,SEED+k,a.width,out)
    fit_end=time.monotonic()
    pred=[]
    for i,(origin,h) in enumerate(zip(d["initial"],d["requested"],strict=True),1):
        pred.append(f(origin,cond(h)))
        if i==1 or i%40==0: print(i,"of",len(d["initial"]),round(time.monotonic()-fit_end,2),"s",flush=True)
    pred=np.stack(pred)
    assert pred.shape==d["initial"].shape and np.isfinite(pred).all()
    np.save(out/"pred.npy",pred,allow_pickle=False)
    stats=dict(method=a.method,key=a.key,fold=k,steps=a.steps,batch=a.batch,width=a.width,
               seed=SEED+k,predicted_shape=list(pred.shape),scale=d["scale"].tolist(),max_train_h=scale,
               training_seconds=fit_end-start,predict_seconds=time.monotonic()-fit_end,wall_seconds=time.monotonic()-start,
               negative_fraction=float((pred<0).mean()),manifest_sha256=digest(PATH),pred_sha256=digest(out/"pred.npy"),
               adapter_sha256=digest(Path(adapter.__file__)),runner_sha256=digest(Path(__file__)))
    if a.method=="devo": stats["backend"]=f.stats
    else:
        import jax
        stats["backend"]=json.loads((out/"cellflow_train.json").read_text())
        stats["backend"]["peak_gpu_mib"]=jax.devices("gpu")[0].memory_stats()["peak_bytes_in_use"]/2**20
    save(out/"run.json",stats)
    print("predicted",k,round(stats["wall_seconds"],2),flush=True)


def score(a,k,out):
    from biowm.m04_population import macro,energy,SCORED_CELLS
    train,scale,trials=data(k)
    with np.load(CACHE/f"{k}.npz",allow_pickle=False) as z: d=dict(z)
    np.testing.assert_array_equal(d["initial"],np.stack([r[0] for r in trials]))
    np.testing.assert_array_equal(d["requested"],[r[1] for r in trials])
    np.testing.assert_array_equal(d["scale"],scale)
    stat=json.loads((out/"run.json").read_text())
    assert stat["manifest_sha256"]==digest(PATH) and stat["pred_sha256"]==digest(out/"pred.npy")
    pred=np.load(out/"pred.npy",allow_pickle=False)
    t=np.array([h for _,_,h in train])
    delta=np.stack([y.mean(0)-x.mean(0) for x,y,_ in train])
    velocity=(t@delta)/(t@t)
    units={}
    for i,(x,h,ob,rng) in enumerate(trials):
        y=ob.value[0]
        y=y[rng.choice(len(y),min(len(y),SCORED_CELLS),replace=False)]/scale
        units[i]=dict(well=ob.independent_unit_id,scores=dict(model=energy(y,pred[i]),
                       persistence=energy(y,x),affine=energy(y,x+velocity*h)))
    scores=macro(units,["model","persistence","affine"])
    with (REF/"population_M04.csv").open() as fp:
        rows=[r for r in csv.DictReader(fp) if int(r["unit"])==k]
    assert rows
    for r in rows:
        for n in ("persistence","affine"):
            np.testing.assert_allclose(scores[n],float(r[n]),rtol=2e-6,atol=1e-8)
    save(out/"metrics.json",dict(method=a.method,key=a.key,fold=k,scores=scores,metric="energy_distance",
               n_requests=len(trials),archive_control_check="PASS",pred_sha256=stat["pred_sha256"]))
    print("scored",k,scores,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","predict","score"])
    p.add_argument("method",choices=["devo","cellflow"])
    p.add_argument("tag")
    p.add_argument("key",choices=["B_M04"])
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--width",type=int,default=256)
    a=p.parse_args()
    assert a.tag.replace("_","").isalnum()
    for k in [1,2]:
        out=HOME/"runs"/a.tag/a.method/a.key/str(k)
        if a.action=="prepare":
            prepare(k)
        elif a.action=="predict":
            if (out/"run.json").exists():
                prev=json.loads((out/"run.json").read_text())
                assert all(prev[n]==getattr(a,n) for n in ("steps","width","batch"))
                assert digest(out/"pred.npy")==prev["pred_sha256"]
                continue
            out.mkdir(parents=True,exist_ok=True)
            predict(a,k,out)
            gc.collect()
        else: score(a,k,out)
