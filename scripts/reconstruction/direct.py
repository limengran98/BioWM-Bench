"""Same-target decision controls. Group exclusions use training-only outcome scaling."""
from collections import defaultdict
from multiprocessing import get_context
import numpy as np
import torch
from torch import nn
from .timing import ROOT, BASE, features, field_data, labels, direct, s02, s02_models
from .common import write, read, OUT

SEEDS = range(3)


def neural(x, y, weights, query, seed):
    torch.manual_seed(6130 + seed)
    # One full batch. Each training field has weight one.
    model = nn.Sequential(nn.Linear(x.shape[1],32),nn.Tanh(),nn.Linear(32,15))
    opt = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=1e-4)
    x,y,w,q = [torch.tensor(v,dtype=torch.float32) for v in (x,y,weights,query)]
    for _ in range(150):
        opt.zero_grad()
        loss = ((model(x)-y).square()*w).sum()/(15*w.sum())
        loss.backward()
        opt.step()
    with torch.inference_mode():
        return model(q).argmax(1).numpy()


def run_group(job):
    fold,program = job
    test = [f for f in data if f.replicate==fold and (not program or f.program==program)]
    fit = [f for f in data if f.replicate!=fold and f.program!=program]
    assert fit and test
    mode = "heldout_replicate" if not program else "heldout_replicate_and_program"
    mu,sd = s02.fit_scale(fit)
    train, target, weights = [],[],[]
    for f in fit:
        votes,n = labels(*field_data(f,mu,sd)[1:])
        ok = n>0
        if ok.any():
            train.append(features(f,mu,sd)[ok])
            target.append(votes[ok]/n[ok,None])
            weights.append(n[ok,None]/n.sum())
    x,y,w = np.vstack(train),np.vstack(target),np.vstack(weights)
    q = np.vstack([features(f,mu,sd) for f in test])
    predictions = {}
    for p,name in ((1,"fixed"),(31,"schedule"),(46,"schedule_history")):
        beta = np.linalg.lstsq(x[:,:p]*np.sqrt(w),y*np.sqrt(w),rcond=None)[0]
        predictions[name,-1] = direct(q,beta)
        if p>1:
            for seed in SEEDS:
                predictions["mlp_"+name,seed] = neural(x[:,1:p],y,w,q[:,1:p],seed)
    results = []
    start = 0
    for f in test:
        votes,n = labels(*field_data(f,mu,sd)[1:])
        stop = start + len(n)
        for (policy,seed),choices in predictions.items():
            hits = votes[np.arange(len(n)), choices[start:stop]].sum()
            results.append(dict(fold=fold,field=f.file_id,program=f.program,split=mode,train_fields=len(fit),
                                policy=policy,seed=seed,hits=hits,peaks=n.sum()))
        start = stop
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    cfg,data = s02_models.load_frozen(ROOT/"a1-binary-v1",BASE/"data/manifests/S02.json",4)
    jobs = sorted({(f.replicate,k) for f in data for k in ("",f.program)})
    with get_context("fork").Pool(9) as pool:
        rows = [r for g in pool.map(run_group,jobs) for r in g]
    old = {(r["field"],r["policy"]):int(r["hits"]) for r in read(OUT/"s02_fields.csv")}
    for r in rows:
        if r["split"]=="heldout_replicate" and r["seed"]==-1:
            assert old[r["field"],r["policy"]]==r["hits"]
    write("s02_direct.csv",rows)
