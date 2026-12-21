"""Score matched changes, conditional identification and sampling repeatability."""
from collections import defaultdict
import csv
from statistics import mean,stdev
import numpy as np
from .inputs import OUT, BUDGETS, rows, read

METHODS=("model","control","shifted")
ERRORS=("energy","wmse","mse","own_control_wmse")
METRICS=ERRORS+("match","rank","centered_cos")
SEED=20261215
PARTITIONS=32


def write(name,records):
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/(name+".tsv")
    temp=path.with_suffix(".tmp")
    with temp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    temp.replace(path)


def grouped(records,*keys):
    ans=defaultdict(list)
    for r in records: ans[tuple(r[k] for k in keys)].append(r)
    return ans


def wmse(observed,predicted):
    w=np.abs(observed)
    assert np.all(w.sum(1)>0)
    return (((observed-predicted)**2*w).sum(1)/w.sum(1)).mean()


def halfwins(x,tol=1e-10):
    return np.mean((x>tol)+.5*(np.abs(x)<=tol))


def match(observed,predicted):
    # Dot product of each pair of predicted changes with its observed contrast.
    gram=predicted@observed.T
    diag=gram.diagonal()
    margin=diag[:,None]+diag[None,:]-gram-gram.T
    return halfwins(margin[np.triu_indices(len(diag),1)])


def identification(observed,predicted):
    from scipy.spatial.distance import cdist
    centered=[x-x.mean(0) for x in (observed,predicted)]
    a,b=centered
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    cos=float((a*b).sum()/denom) if min(np.linalg.norm(a),np.linalg.norm(b))>1e-10 else None
    d=cdist(predicted,observed,"cityblock")
    rank=halfwins((d-d.diagonal()[:,None])[~np.eye(len(d),dtype=bool)])
    return dict(match=match(observed,predicted),rank=rank,centered_cos=cos)


def split_half(queries,seed):
    rng=np.random.default_rng(seed)
    scores=[]
    for _ in range(PARTITIONS):
        a,b=[],[]
        for q in queries:
            left,right=np.array_split(rng.permutation(len(q.truth)),2)
            a.append(q.truth[left].mean(0))
            b.append(q.truth[right].mean(0))
        scores.append(match(np.stack(a),np.stack(b)))
    return mean(scores)


def evaluate_panel(queries):
    from biowm.o02_benchmark import population_distance
    assert len({q.label for q in queries})==len(queries)
    y=np.stack([q.truth.mean(0) for q in queries])
    ctrl=np.stack([q.control.mean(0) for q in queries])
    observed=y-ctrl.mean(0)
    output={}
    for m in METHODS:
        pred=np.stack([q.predictions[m].mean(0) for q in queries])-ctrl
        score=dict(energy=mean(population_distance(q.truth,q.predictions[m]) for q in queries),
                   wmse=wmse(observed,pred),mse=np.square(pred-observed).mean(),
                   own_control_wmse=wmse(y-ctrl,pred))
        if len(queries)>1: score.update(identification(observed,pred))
        else: score.update({k:None for k in METRICS[len(ERRORS):]})
        output[m]=score
    return output


def panel_scores():
    from .panels import panels
    data=[]
    repeat={}
    for (i,f),metric in rows().items():
        for b,queries in panels(i,f,metric):
            contexts=defaultdict(list)
            for q in queries: contexts[q.context].append(q)
            for j,(ctx,group) in enumerate(contexts.items()):
                eligible=len(group)>1
                if eligible:
                    # Reuse splits only where the exact same query panel occurs.
                    import hashlib
                    fingerprint=hashlib.sha256()
                    for q in group:
                        fingerprint.update(np.ascontiguousarray(q.truth).tobytes())
                        fingerprint.update(str(q.truth.shape).encode())
                    key=fingerprint.hexdigest()
                    if key not in repeat:
                        repeat[key]=split_half(group,SEED+int(key[:8],16))
                scores=evaluate_panel(group)
                for m,v in scores.items():
                    data.append(dict(id=f"F{i}",fold=f,budget=b,panel=j,conditions=len(group),predictor=m,
                                     repeatability=repeat[key] if eligible else None,**v))
        if f==1: print(f"F{i} scored",flush=True)
    return data


def avg_valid(records,key,weight=None):
    x=[s for s in records if s[key] not in (None,"")]
    if not x:return None
    return float(np.average([float(s[key]) for s in x],weights=[int(s[weight]) for s in x] if weight else None))


def aggregate(data):
    integrate=np.trapezoid if hasattr(np,"trapezoid") else np.trapz
    ref={(r["id"],int(r["fold"]),r["budget"]):r for r in read(BUDGETS)}
    points=[]
    for (rid,f,b,m),g in grouped(data,"id","fold","budget","predictor").items():
        tag=ref[rid,int(f),str(b)]
        result={k:avg_valid(g,k,"conditions" if k in ERRORS else None) for k in METRICS+("repeatability",)}
        expected=float(tag[dict(model="score",control="control",shifted="affine")[m]])
        diff=abs(result["energy"]-expected)
        if not np.isclose(expected,result["energy"],rtol=2e-5,atol=2e-7):
            raise ValueError((rid,f,b,m,result["energy"],expected))
        points.append(dict(id=rid,source=tag["source"],fold=int(f),budget=int(b),predictor=m,
                           queries=sum(int(r["conditions"]) for r in g),eligible_panels=sum(int(r["conditions"])>1 for r in g),
                           cosine_panels=sum(r["centered_cos"] not in ("",None) for r in g),
                           energy_abs_diff=diff,**result))
    assert len(points)==304*3
    folds=[]
    for (rid,src,f,m),g in grouped(points,"id","source","fold","predictor").items():
        g.sort(key=lambda r:r["budget"])
        x=np.array([r["budget"] for r in g])
        assert x[0]==0 and np.all(np.diff(x)>0)
        for stage in ["zero","auc","final"]:
            out=dict(id=rid,source=src,fold=f,stage=stage,predictor=m)
            for key in METRICS+("repeatability",):
                y=[r[key] for r in g]
                if stage=="auc":
                    out[key]=None if None in y else integrate(y,x)/x[-1]
                else: out[key]=y[0 if stage=="zero" else -1]
            if stage=="auc":
                expected=float(ref[rid,f,"AUC"][dict(model="score",control="control",shifted="affine")[m]])
                assert np.isclose(expected,out['energy'],rtol=2e-5,atol=2e-7)
            folds.append(out)
    meta={r['id']:r for r in read(BUDGETS.parent/"comparisons.csv")}
    summary=[]
    for (rid,src,stage),g in grouped(folds,"id","source","stage").items():
        r=meta[rid]
        out=dict(id=rid,source=src,model=r["model"],setting=r["setting"],stage=stage,n=int(r["n"]),
                 repeatability=avg_valid(g,"repeatability"))
        by_method={m:{r['fold']:r for r in g if r['predictor']==m} for m in METHODS}
        assert all(len(x)==out["n"] for x in by_method.values())
        for k in METRICS:
            v={}
            for m in METHODS:
                v[m]={j:q[k] for j,q in by_method[m].items() if q[k] is not None}
                values=list(v[m].values())
                out[k+"_"+m+"_n"]=len(values)
                out[k+"_"+m]=mean(values) if values else None
                out[k+"_"+m+"_sd"]=stdev(values) if len(values)>1 else None
            for refname in ("shifted","control"):
                pairs=sorted(set(v["model"])&set(v[refname]))
                deltas=[(v["model"][j]-v[refname][j])*(-1 if k in ERRORS else 1) for j in pairs]
                name=k+"_gain_vs_"+refname
                out[name]=mean(deltas) if deltas else None
                out[name+"_sd"]=stdev(deltas) if len(pairs)>1 else None
                out[name+"_wins"]=sum(x>1e-10 for x in deltas) if pairs else None
                out[name+"_ties"]=sum(abs(x)<=1e-10 for x in deltas) if pairs else None
        summary.append(out)
    assert len(summary)==69
    return points,folds,summary


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-panels",action="store_true")
    args=parser.parse_args()
    data=read(OUT/"panels.tsv","\t") if args.from_panels else panel_scores()
    points,folds,summary=aggregate(data)
    if not args.from_panels:write("panels",data)
    write("budgets",points)
    write("folds",folds)
    write("summary",summary)
    print("Max energy discrepancy",max(p["energy_abs_diff"] for p in points))
    for stage in ("zero","auc","final"):
        print(stage)
        for k in METRICS:
            a=[r[k+"_gain_vs_shifted"] for r in summary if r["stage"]==stage and r[k+"_gain_vs_shifted"] is not None]
            print(k,len(a),sum(x>1e-10 for x in a),sum(abs(x)<=1e-10 for x in a))


if __name__=="__main__":
    main()
