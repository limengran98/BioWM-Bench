"""A2 measured-origin baselines. Estimate mean drift only on the training partition."""
from statistics import mean
import numpy as np
from biowm import m04_population as pop, o03_benchmark as o3
from biowm.o03_state import SCORED_CELLS
from biowm.o02_benchmark import SEED
from biowm.o10_benchmark import energy
from scripts.compare_o04_o06_a2_origins import sampled_cells
from .common import BASE, archive, write
from .transfer import check, doc

REF = {(r["source"],r["code"],r["unit"]):float(r["reference"])
       for r in archive() if r["series"]=="共同起点"}
CODES = ("B09","B10","B11","B13")


def records(source, key, codes, n, persistence, drift):
    for code in codes:
        np.testing.assert_allclose(persistence,REF[source,code,key],rtol=2e-6,atol=1e-8)
        yield dict(source=source,unit=key,method=code,draws=n,persistence=persistence,affine=drift)


def snapshot(root, source):
    for pointer in sorted(root.glob("dataset-fold-*.json")):
        meta = doc(pointer)
        target = int(meta["target_minute"])
        check(root / "run-spec.json", meta["run_spec_sha256"])
        hashes = meta.get("matrices",meta.get("arrays"))
        def read(role):
            path = root / f"fold-{target}.{role}.npz"
            check(path,hashes[path.name])
            with np.load(path) as data:
                return dict(data)
        train = {int(k[1:]):v for k,v in read("fit").items()}
        t = np.array(sorted(train))
        assert len(t)>1 and max(t)<target
        means = np.stack([train[h].mean(0,dtype=float) for h in t])
        slope = (t-t.mean()) @ means / ((t-t.mean())**2).sum()
        delta = slope * (target-max(t))
        y = read("truth")["expression"]
        estimates = []
        for i in range(32):
            x = sampled_cells(train[max(t)],len(y),SEED+target+i,source)
            estimates.append([energy(y,x), energy(y,x+delta)])
        for code in CODES:
            n = 1 if source in ("O04","O06") and code in ("B09","B10") else 32
            yield from records(source,str(target),[code],n,*np.mean(estimates[:n],axis=0))


def measured_pairs(root):
    spec = doc(root/"run-spec.json")
    for key, fold in spec["folds"].items():
        fit0, fit1, origin, truth = [o3.snapshot_file(root,int(key),fold,r) for r in
                                    ("fit_origin","fit_target","query_origin","truth")]
        elapsed = spec["fit_target_hour"]-spec["origin_hour"]
        horizon = spec["query_target_hour"]-spec["origin_hour"]
        # One common velocity, no guide identity fed into the predictor.
        rate = np.mean([(fit1[g].mean(0)-fit0[g].mean(0))/elapsed for g in spec["groups"]],0)
        rng = np.random.default_rng(SEED+int(key))
        scores = []
        for g in spec["groups"]:
            x,y = origin[g],truth[g]
            a = x[rng.choice(len(x),SCORED_CELLS,replace=len(x)<SCORED_CELLS)]
            b = y[rng.choice(len(y),min(len(y),SCORED_CELLS),replace=False)]
            scores.append([energy(b,a), energy(b,a+rate*horizon)])
        yield from records("O03",key,CODES,1,*np.mean(scores,axis=0))


def wells(root):
    path = root/"dataset.json"
    for key in doc(root/"run-spec.json")["folds"]:
        def examples(part):
            return list(pop.adapter().examples(path,"A2",pop.VARIANT,part,fold=key))
        train,scale,_ = pop.standardize(examples("train"))
        t = np.asarray([h for x,y,h in train])
        delta = np.stack([y.mean(0) - x.mean(0) for x,y,h in train])
        velocity = (t @ delta)/(t @ t)
        results = {}
        for i,(req,ob) in enumerate(examples("test")):
            rng = np.random.default_rng(SEED+int(key)+i)
            x = req.observations[0].values / scale
            y = ob.value[0]
            n = pop.SCORED_CELLS
            x = x[rng.choice(len(x),n,replace=len(x)<n)]
            y = y[rng.choice(len(y),min(len(y),n),replace=False)]/scale
            results[i] = {"well":ob.independent_unit_id,
                          "scores":{"p":energy(y,x),"a":energy(y,x+velocity*pop.elapsed_hours(req))}}
        score = pop.macro(results,["p","a"])
        yield from records("M04",key,CODES,1,score["p"],score["a"])


if __name__ == "__main__":
    import sys
    for source in sys.argv[1:] or ["M04","O01","O02","O03","O04","O06"]:
        root, = (BASE/"runs"/source).glob("a2-*-v1")
        rows = list(wells(root) if source=="M04" else measured_pairs(root) if source=="O03"
                    else snapshot(root,source))
        assert len(rows)==8
        write(f"population_{source}.csv",rows)
        print(source,"done",flush=True)
