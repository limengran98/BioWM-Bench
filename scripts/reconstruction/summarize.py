"""Join the supplementary comparisons to every formal evidence row by ID and group."""
from collections import defaultdict
from statistics import mean, median
from math import comb
import numpy as np
from biowm.catalog import paper_record
from .common import OUT, CAT, BY_ID, archive, read, write, groups

NAMES = "ARX LGSSM GRU TCN Transformer LatentODE NeuralCDE LatentSDE scNODE MIOFlow CPA GEARS State TxPert scLAMBDA".split()


def avg(rows, key):
    return mean(float(r[key]) for r in rows)


def contrast(x, y):
    return (x-y)/y


def sign_p(vals):
    n = sum(v != 0 for v in vals)
    k = min(sum(v>0 for v in vals), sum(v<0 for v in vals))
    return min(1., 2*sum(comb(n,i) for i in range(k+1))/2**n)


def summaries():
    rows = list(archive())
    assert len(CAT)==238 and len({x["source_id"] for x in CAT})==23
    assert len({(x["source_id"],x["method_id"]) for x in CAT})==142
    assert len(rows)==1954 and all(float(r["model"])==float(r["replay"]) for r in rows)
    by_series = groups(rows,"id","series")
    for (rid,series), arr in by_series.items():
        meta = BY_ID[rid]["series"][series]
        assert len(arr)==meta["test_groups"]==len({r["unit"] for r in arr})
        np.testing.assert_allclose([avg(arr,"model"),avg(arr,"reference")],
                                   [meta["model_mean"],meta["control_mean"]],rtol=1e-9,atol=1e-10)
    prefixes = {(r["source"],r["fold"]):r for p in OUT.glob("forecast_*.csv") for r in read(p)}
    pop = {(r["source"],r["method"],r["unit"]):r for p in OUT.glob("population_*.csv") for r in read(p)}
    protein = groups(read(OUT/"s09_paired.csv"),"fold")
    b = {(k,r["fold"],r["control"]):r for p in OUT.glob("transfer_*.csv") for r in read(p)
         for k in r["ids"].split()}
    c = {(r["fold"],r["base"],r["policy"]):r for r in read(OUT/"tahoe_C.csv")}
    d = {(r["fold"],r["base"],r["order"]):r for r in read(OUT/"tahoe_D.csv")}
    assert (len(prefixes),len(pop),len(protein),len(c),len(d))==(49,48,3,56,56)
    matched, results = [],[]
    for archived in CAT:
        m = paper_record(archived)
        rid,task,s,k = m["result_id"],m["task"],m["source_id"],m["method_id"]
        series = m["primary_series"]
        scores = by_series[rid,series]
        rec = dict(id=rid,source=s,task=task,code=k,model=NAMES[int(k[1:])-1],
                   setting=m["setting"],series=series)
        fold_scores = []
        for r in scores:
            u = r["unit"]
            if task in ("A1","A4"):
                ctrl, val = "direct_ridge", prefixes[s,u]["ridge"]
            elif task=="A2":
                ctrl, val = "mean_drift",pop[s,k,u]["affine"]
            elif task=="A3":
                ctrl, val = "151_frame_ridge",avg(protein[u,],"all")
            elif task=="B":
                ctrl, val = "affine_control",b[rid,u,"affine"]["auc"]
            elif task=="C":
                ctrl, val = "affine_corrected",c[u,"affine","cumulative_residual"]["auc"]
            elif task=="D":
                ctrl, val = "affine_coverage",d[u,"affine","coverage_first"]["b16"]
            else:
                raise ValueError(task)
            fold_scores.append(dict(**rec,group=u,original_model=float(r["model"]),
                                    original_reference=float(r["reference"]),added_control=ctrl,added_score=float(val)))
        matched.extend(fold_scores)
        model,ref,linear = (avg(fold_scores,x) for x in ("original_model","original_reference","added_score"))
        results.append(dict(**rec,n=len(scores),original_model=model,original_reference=ref,added_control=ctrl,
                            added_score=linear,model_vs_added_relative=contrast(model,linear),
                            model_wins_old=int(model<ref),added_wins=int(linear<model),
                            added_wins_over_1pct=int(linear<.99*model),
                            added_wins_over_5pct=int(linear<.95*model),
                            groups_favor_added=sum(v["original_model"]>v["added_score"] for v in fold_scores)))
    assert len(matched)==967
    write("paired_groups.csv", matched)
    write("comparisons.csv",results)
    summary, tests = [],[]
    for (task,),arr in groups(results,"task").items():
        count = len(arr)
        block = []
        for (s,),x in groups(arr,"source").items():
            # Each source is one unit. Show a sensitivity collapsing multiple settings per method.
            effect = median(r["model_vs_added_relative"] for r in x)
            nested = median(median(r["model_vs_added_relative"] for r in a) for a in groups(x,"code").values())
            block.append(effect)
            summary.append(dict(task=task,source=s,results=len(x),added_wins=sum(r["added_wins"] for r in x),
                                median_relative=effect,method_balanced_median=nested))
        name = arr[0]["added_control"]
        old = sum(r["model_wins_old"] for r in arr)
        new = sum(r["added_wins"] for r in arr)
        lost = sum(r["model_wins_old"]*r["added_wins"] for r in arr)
        tests.append(dict(task=task,control=name,rows=count,model_wins_original=old,
                          added_wins=new,added_wins_1pct=sum(r["added_wins_over_1pct"] for r in arr),
                          added_wins_5pct=sum(r["added_wins_over_5pct"] for r in arr),
                          old_wins_lost=lost,sources=len(block),source_medians_favor_added=sum(t>0 for t in block),
                          median_effect=median(block),sign_p=sign_p(block)))
    for j, item in enumerate(sorted(tests,key=lambda x:x["sign_p"])):
        prev = min(1.,max(0 if j==0 else prev,item["sign_p"]*(len(tests)-j)))
        item["holm_7"]=prev
    write("by_source.csv",summary)
    write("by_task.csv",tests)
    ranks = []
    a4 = [r for r in rows if r["task_id"]=="A4"]
    for strata in (["source"],["source","unit"]):
        for key,arr in groups(a4,*strata).items():
            pool = {}
            for (method,),vals in groups(arr,"method").items():
                pivot = groups(vals,"series")
                before,after,gain = [pivot[s,] for s in ("看到新读数前","看到新读数后","误差降幅")]
                x,y = avg(before,"model"),avg(after,"model")
                z = avg(gain,"model")-avg(gain,"reference")
                np.testing.assert_allclose(z,x-y-avg(before,"reference")+avg(after,"reference"),atol=1e-7)
                pool[method] = (x,y,z)
            assert len(pool)==8
            for omit in ("none","ARX"):
                keep = [m for m in pool if m!=omit]
                for col in (0,1,2):
                    assert len(set(pool[m][col] for m in keep))==len(keep)
                chosen = max(keep,key=lambda m:pool[m][2])
                x,y,z = pool[chosen]
                ranks.append(dict(source=key[0],group=key[1] if len(key)>1 else "all",omit=omit,
                                  winner_gain=chosen,extra=z,initial_rank=1+sum(pool[m][0]<x for m in keep),
                                  final_rank=1+sum(pool[m][1]<y for m in keep),n=len(keep),
                                  winner_final=min(keep,key=lambda m:pool[m][1])))
    write("update_ranks.csv",ranks)
    print("Verified",len(results),"results and",len(matched),"group comparisons")


def decision():
    base = read(OUT/"s02_fields.csv")
    folds = []
    for (policy,fold),rs in groups(base,"policy","fold").items():
        novel = [r for r in rs if int(r["novel_peaks"])]
        folds.append(dict(source="S02",channel="ERK",fold=fold,policy=policy,
                          hit=mean(int(r["hits"])/int(r["peaks"]) for r in rs),
                          yield_per_origin=mean(int(r["hits"])/int(r["origins"]) for r in rs),
                          eligible=sum(int(r["peaks"]) for r in rs),origins=sum(int(r["origins"]) for r in rs),
                          unseen_segment_hit=mean(int(r["novel_hits"])/int(r["novel_peaks"]) for r in novel) if novel else "",
                          forecast_nmae=avg(rs,"nmae") if rs[0]["nmae"] else ""))
    assert len(folds)==75
    for (policy,fold),rs in groups(read(OUT/"s02_sensitivity.csv"),"policy","fold").items():
        folds.append(dict(source="S02",channel="ERK",fold=fold,policy=policy,
                          hit=mean(int(r["hits"])/int(r["peaks"]) for r in rs),
                          yield_per_origin="",eligible=sum(int(r["peaks"]) for r in rs),
                          origins="",unseen_segment_hit="",forecast_nmae=""))
    for (chan,policy,fold),rs in groups(read(OUT/"m03_timing.csv"),"channel","policy","fold").items():
        by_colony = groups(rs,"colony")
        def rates(denom):
            values = defaultdict(list)
            for (col,),cc in by_colony.items():
                n = sum(int(r[denom]) for r in cc)
                if n:
                    values[col.rsplit("/",1)[0]].append(sum(int(r["hits"]) for r in cc)/n)
            assert len(values)==2
            return mean(mean(v) for v in values.values())
        folds.append(dict(source="M03",channel=chan,fold=fold,policy=policy,hit=rates("peaks"),
                          yield_per_origin=rates("origins"),eligible=sum(int(r["peaks"]) for r in rs),
                          origins=sum(int(r["origins"]) for r in rs),unseen_segment_hit="",forecast_nmae=""))
    write("timing_folds.csv",folds)
    res = []
    for (s,ch),rr in groups(folds,"source","channel").items():
        pairs = groups(rr,"policy")
        schedule = {r["fold"]:r["hit"] for r in pairs["schedule",]}
        for (m,),arr in pairs.items():
            gap = np.asarray([schedule[r["fold"]]-r["hit"] for r in arr])
            ci = np.quantile(np.random.default_rng(20261208).choice(gap,(20000,len(gap))).mean(1),[.025,.975])
            res.append(dict(source=s,channel=ch,policy=m,n=len(arr),hit=avg(arr,"hit"),
                            yield_per_origin=avg(arr,"yield_per_origin") if arr[0]["yield_per_origin"]!="" else "",
                            schedule_minus_policy=gap.mean(),ci_low=ci[0],ci_high=ci[1],
                            folds_favor_schedule=int((gap>0).sum())))
    write("timing_summary.csv",res)
    direct = read(OUT/"s02_direct.csv")
    assert len(direct)==66*2*9
    items = []
    for (split,policy,seed),rs in groups(direct,"split","policy","seed").items():
        scores = {f"fold_{f}":mean(int(r["hits"])/int(r["peaks"]) for r in g)
                  for (f,),g in groups(rs,"fold").items()}
        assert len(scores)==5
        items.append(dict(split=split,policy=policy,seed=seed,hit=mean(scores.values()),**scores))
    write("direct_summary.csv",items)


if __name__ == "__main__":
    summaries()
    decision()
