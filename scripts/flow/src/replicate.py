"""Run on archived BioWM-Bench matrices. Training never reads the query outcomes."""
import argparse
import csv
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import time
from itertools import combinations

import numpy as np

HERE = Path(__file__).resolve().parent
HOME = HERE.parent
PROJECT = HOME.parents[1]
RUN = PROJECT / "persistent/biowm-share/payload/runs"
REF = PROJECT / "reports/reconstruction"
SEED = 20261122
DATA = {
    "B_O04": "O04/a2-timecourse-wells-v1",
    "E_O04": "O04/b-pulse-duration-v1",
    "B_O01": "O01/a2-a549-v1",
    "B_O02": "O02/a2-kcl-v1",
}


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def save(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2))
    temp.replace(path)


def read_fold(key, k):
    path = RUN / DATA[key]
    manifest = path / f"dataset-fold-{k}.json"
    desc = json.loads(manifest.read_text())
    spec_path = path / "run-spec.json"
    assert digest(spec_path) == desc.get("run_spec_sha256", desc.get("spec_sha256"))
    spec = json.loads(spec_path.read_text())
    paper, source = key.split("_")
    assert spec["source"] == source and spec["task"] == {"B":"A2","E":"B"}[paper]
    detail = spec["folds"][str(k)]
    def load(role):
        f = path / f"fold-{k}.{role}.npz"
        assert digest(f) == desc.get("matrices", desc.get("arrays"))[f.name]
        with np.load(f,allow_pickle=False) as z:
            arrays = dict(z)
        assert all(v.ndim == 2 and v.shape[1] == 128 and np.isfinite(v).all() for v in arrays.values())
        return arrays
    return detail, load, digest(manifest)


def inputs(key, k):
    info, load, sha = read_fold(key, k)
    fit = load("fit")
    seed = SEED + k
    if key.startswith("B_"):
        times = info["train_minutes"]
        assert times == sorted(set(times)) and max(times) < k == info["target_minute"]
        assert set(fit) == {f"t{t}" for t in times}
        scale = float(max(times))
        cov = lambda s,t: np.array([s/scale,t/scale], dtype=np.float32)
        pairs = [(fit[f"t{i}"],fit[f"t{j}"],cov(i,j)) for i,j in combinations(times,2)]
        x = fit[f"t{times[-1]}"]
        def draw(i):
            rng = np.random.default_rng(seed+i)
            wells = np.split(x, 2 if key=="B_O04" else 1)
            return np.concatenate([w[rng.choice(len(w),256//len(wells),replace=False)] for w in wells])
        return pairs,np.stack([draw(i) for i in range(32)]),cov(times[-1],k),scale,sha
    days = info["days_by_well"]
    assert k == info["heldout_days"] and set(fit)==set(info["fit"])
    assert not set(fit).intersection(info["support_by_query"])
    assert all(days[w]!=k for w in fit)
    groups = {d:np.concatenate([v for w,v in fit.items() if days[w]==d])
              for d in sorted({days[w] for w in fit})}
    scale = float(max(groups))
    cov = lambda t: np.array([0,t/scale],dtype=np.float32)
    pairs = [(groups[0],v,cov(t)) for t,v in groups.items() if t]
    rng = np.random.default_rng(seed)
    x = np.concatenate([v[rng.choice(len(v),32,replace=False)] for w,v in fit.items() if days[w]==0])
    assert x.shape == (64,128)
    return pairs,x[None],cov(k),scale,sha


def predict(args, key, k, out):
    start = time.monotonic()
    pairs, x, c, scale, sha = inputs(key,k)
    adapter = importlib.import_module(args.method+"_adapter")
    seed = SEED + k + args.seed_offset
    print("fit",args.method,key,k, "groups",len(pairs),"inference",x.shape,flush=True)
    f = adapter.fit(pairs,args.steps,args.batch,seed,args.width,out)
    fit_end = time.monotonic()
    raw = f(x.reshape(-1,x.shape[-1]),c).reshape(x.shape)
    assert np.isfinite(raw).all()
    np.save(out/"pred.npy",raw,allow_pickle=False)
    stats = dict(method=args.method,key=key,fold=k,steps=args.steps,batch=args.batch,
                 seed=seed,width=args.width,scale=scale,query=c.tolist(),groups=[a[2].tolist() for a in pairs],
                 training_seconds=fit_end-start,predict_seconds=time.monotonic()-fit_end,
                 wall_seconds=time.monotonic()-start,negative_fraction=float((raw<0).mean()),
                 predicted_shape=list(raw.shape),manifest_sha256=sha,
                 adapter_sha256=digest(Path(adapter.__file__)),runner_sha256=digest(Path(__file__)),
                 pred_sha256=digest(out/"pred.npy"))
    if args.method=="devo":
        stats["backend"] = f.stats
    else:
        import jax
        stats["backend"] = json.loads((out/"cellflow_train.json").read_text())
        stats["backend"]["peak_gpu_mib"] = jax.devices("gpu")[0].memory_stats()["peak_bytes_in_use"]/2**20
    save(out/"run.json",stats)
    print("predicted",key,k,round(stats["wall_seconds"],2),"s",flush=True)


def evaluate(args,key,k,out):
    from biowm.o02_benchmark import population_distance
    from biowm.o04_pulse_models import scores_for_query
    from scripts.compare_o04_o06_a2_origins import sampled_cells
    info, load, sha = read_fold(key,k)
    _, x, _, _, _ = inputs(key,k)
    fit = load("fit")
    run = json.loads((out/"run.json").read_text())
    assert sha==run["manifest_sha256"] and digest(out/"pred.npy")==run["pred_sha256"]
    pred = np.load(out/"pred.npy",allow_pickle=False)
    assert pred.shape==x.shape and np.isfinite(pred).all()
    if key.startswith("B_"):
        target = load("truth")["expression"]
        source = key.split("_")[1]
        t = np.array(info["train_minutes"])
        means = np.stack([fit[f"t{i}"].mean(0,dtype=float) for i in t])
        slope = (t-t.mean()) @ means / ((t-t.mean())**2).sum()
        delta = slope * (k-max(t))
        for i, sample in enumerate(x):
            np.testing.assert_array_equal(sample,sampled_cells(fit[f"t{max(t)}"],len(target),SEED+k+i,source))
        # Follow the native B scorer on the unmodified output.
        draws = {name:[population_distance(target,a) for a in values]
                 for name,values in (("model",pred),("persistence",x),("affine",x+delta))}
        scores = {name:float(np.mean(values)) for name,values in draws.items()}
        with (REF/f"population_{source}.csv").open() as fp:
            matches = [row for row in csv.DictReader(fp) if int(row["unit"])==k and int(row["draws"])==32]
        assert matches
        for name in ("persistence","affine"):
            for row in matches:
                np.testing.assert_allclose(scores[name],float(row[name]),rtol=2e-6,atol=1e-8)
        report = dict(metric="energy_distance",draws=draws,scores=scores)
    else:
        truth = load("withheld")
        days = info["days_by_well"]
        assert set(truth)==set(info["support_by_query"]) and all(days[q]==k for q in truth)
        base = np.concatenate([v for w,v in fit.items() if not days[w]]).mean(0)
        times = np.array([days[w] for w in fit],dtype=float)
        diffs = np.stack([v.mean(0)-base for v in fit.values()])
        shift = k*(times @ diffs)/(times @ times)
        candidates = dict(model=pred[0],control=x[0],affine=x[0]+shift)
        queries = {name:{q:scores_for_query(a,q,s,truth) for q,s in info["support_by_query"].items()}
                   for name,a in candidates.items()}
        scores = {name:float(np.mean([v["budget_auc"] for v in q.values()])) for name,q in queries.items()}
        curves = {name:np.mean([[p["energy_distance"] for p in v["curve"]] for v in q.values()],axis=0).tolist()
                  for name,q in queries.items()}
        with (REF/"transfer_O04.csv").open() as fp:
            ref = {r["control"]:r for r in csv.DictReader(fp) if int(r["fold"])==k}
        for name in ("control","affine"):
            np.testing.assert_allclose(scores[name],float(ref[name]["auc"]),rtol=2e-6,atol=1e-8)
            np.testing.assert_allclose(curves[name],np.fromstring(ref[name]["energies"],sep=" "),rtol=2e-6)
        report = dict(metric="budget_auc",curves=curves,scores=scores,queries=queries)
    report.update(method=run["method"],key=key,fold=k,archive_control_check="PASS",pred_sha256=run["pred_sha256"])
    save(out/"metrics.json",report)
    print("scored",key,k,scores,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["predict","score"])
    p.add_argument("method",choices=["devo","cellflow"])
    p.add_argument("tag")
    p.add_argument("keys",nargs="+",choices=DATA)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--fold",type=int)
    p.add_argument("--seed-offset",type=int,default=0)
    args = p.parse_args()
    assert args.tag.replace("_","").isalnum()
    for key in args.keys:
        folds = sorted(int(s.stem.split("-")[-1]) for s in (RUN/DATA[key]).glob("dataset-fold-*.json"))
        assert folds and (args.fold is None or args.fold in folds)
        for k in folds:
            if args.fold is not None and args.fold!=k: continue
            out = HOME/"runs"/args.tag/args.method/key/str(k)
            if args.action=="predict":
                if (out/"run.json").exists():
                    prev = json.loads((out/"run.json").read_text())
                    assert prev["seed"]==SEED+k+args.seed_offset
                    assert all(prev[a]==getattr(args,a) for a in ("method","steps","batch","width"))
                    assert digest(out/"pred.npy")==prev["pred_sha256"]
                    continue
                out.mkdir(parents=True,exist_ok=True)
                predict(args,key,k,out)
                gc.collect()
            else:
                evaluate(args,key,k,out)


if __name__=="__main__":
    main()
