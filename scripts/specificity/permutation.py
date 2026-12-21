"""Post hoc within-context label randomization, conditional on the fitted outputs."""
import argparse
from collections import defaultdict
import numpy as np
from .inputs import rows, OUT, read
from .panels import panels
from .score import write,SEED

DRAWS=20000


def shuffled_score(y, forecasts, rng, draws=DRAWS):
    """Include the identity permutation in row zero for an implementation cross-check."""
    return score_products([p@y.T for p in forecasts], rng, draws)


def score_products(matrices, rng, draws=DRAWS):
    """Evaluate a paired assignment difference from two square product matrices."""
    n = len(matrices[0])
    assert n >= 2 and len(matrices) == 2 and all(m.shape == (n,n) for m in matrices)
    a,b=np.triu_indices(n,1)
    score=np.empty(draws+1)
    if n==2:
        margin=[m[0,0]+m[1,1]-m[0,1]-m[1,0] for m in matrices]
        observed=sum(s*(int(v>1e-10)-int(v< -1e-10)) for v,s in zip(margin,[.5,-.5]))
        score[0]=observed
        score[1:]=observed*rng.choice([-1,1],size=draws)
        return score
    for first in range(0,len(score),128):
        size=min(128,len(score)-first)
        idx=rng.permuted(np.broadcast_to(np.arange(n),(size,n)),axis=1)
        if first==0:idx[0]=np.arange(n)
        x,z=idx[:,a],idx[:,b]
        def probability(g):
            v=g[a,x]+g[b,z]-g[a,z]-g[b,x]
            return ((v>1e-10)+.5*(abs(v)<=1e-10)).mean(axis=1)
        score[first:first+size]=probability(matrices[0])-probability(matrices[1])
    return score


def holm(items):
    pmax=0.
    for rank,r in enumerate(sorted(items,key=lambda r:r['p_upper'])):
        pmax=max(pmax,(len(items)-rank)*r['p_upper'])
        r["holm"]=min(pmax,1.)


def export_products(path):
    """Save aggregate, doubly centered dot products without cell or condition labels."""
    products = {}
    for (i,f),metric in rows().items():
        b,q = next(iter(panels(i,f,metric)))
        assert b == 0
        by = defaultdict(list)
        for x in q:
            by[x.context].append(x)
        for j,g in enumerate(by.values()):
            if len(g)<2:
                continue
            y = np.stack([x.truth.mean(0) for x in g])
            preds = [np.stack([x.predictions[m].mean(0)-x.control.mean(0) for x in g])
                     for m in ("model","shifted")]
            # Row and column offsets cancel in every correct-versus-swapped margin.
            y = y - y.mean(0)
            products[f"F{i}_{f}_{j}"] = np.stack([(p-p.mean(0))@y.T for p in preds])
    assert len(products) == 784
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **products)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-products", action="store_true", help="Use the portable score matrices")
    mode.add_argument("--export-only", action="store_true", help="Build matrices and stop")
    args = parser.parse_args()
    path = OUT/"assignment_products.npz"
    if not args.from_products:
        export_products(path)
    if args.export_only:
        return
    ref = {r["id"]:r for r in read(OUT/"summary.tsv","\t") if r["stage"]=="zero"}
    metadata = read(OUT/"panels.tsv","\t")
    sizes = {r["id"]+"_"+r["fold"]+"_"+r["panel"]:int(r["conditions"]) for r in metadata
             if r["predictor"]=="model" and r["budget"]=="0" and int(r["conditions"])>1}
    groups = defaultdict(list)
    with np.load(path, allow_pickle=False) as products:
        assert set(sizes) == set(products.files)
        for key in products.files:
            rid,fold,ctx = key.split("_")
            i,f,j = int(rid[1:]),int(fold),int(ctx)
            pair = products[key]
            assert pair.shape == (2,sizes[key],sizes[key])
            rng = np.random.default_rng([SEED,i,f,j])
            groups[rid,f].append(score_products(pair, rng))
    effects = defaultdict(list)
    for (rid,f), values in groups.items():
        effects[rid].append(np.mean(values,axis=0))
    result=[]
    for rid,v in sorted(effects.items()):
        score=np.mean(v,axis=0)
        observed=score[0]
        assert abs(observed-float(ref[rid]["match_gain_vs_shifted"]))<1e-9
        p=(1+int(np.sum(score[1:]>=observed-1e-10)))/(DRAWS+1)
        result.append(dict(id=rid,source=ref[rid]["source"],model=ref[rid]["model"],n=len(v),
                           draws=DRAWS,gain=observed,permutation_mean=score[1:].mean(),p_upper=p))
    assert len(result)==21
    holm(result)
    write("permutation",result)
    for r in result:
        if r['gain']>0:print(r)


if __name__=="__main__":
    main()
