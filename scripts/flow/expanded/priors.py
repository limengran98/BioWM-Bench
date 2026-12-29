"""Use the same public GO and gene tables as the historical O03/O07 protocols.

Only training target descriptors determine centering, PCs and common scale.
The fitting and prediction code never opens support or query outcomes.
"""
from pathlib import Path
import argparse, csv, gc, importlib, json, sys, time
from statistics import mean, stdev
import numpy as np
X=Path(__file__).resolve().parent
P=X.parent
sys.path.insert(0,str(P/"src"))
import pooled
from pilot import RUN, SEED, digest, save

ROOT=X/"priors"
KEYS={"E_O03":range(1,7),"E_O07novel":range(1,4)}
KINDS=("go","gene")
CONTROL="NO-TARGET"

def read(path):
    return json.loads(path.read_text())

def project(raw,anchors,query):
    # Train-only basis, a common scalar, no outcome-driven feature selection.
    keep=[t for t in anchors if t!=CONTROL and t in raw]
    arr=np.stack([raw[t] for t in keep]).astype(float)
    arr/=np.maximum(np.linalg.norm(arr,axis=1,keepdims=True),1e-12)
    center=arr.mean(0)
    _,s,basis=np.linalg.svd(arr-center,full_matrices=False)
    basis=basis[:min(32,int((s>s[0]*1e-7).sum()))].T
    assert len(keep)>1 and basis.shape[1]>0
    # Choose deterministic signs in the orthogonal projection.
    basis*=np.sign(basis[np.abs(basis).argmax(axis=0),np.arange(basis.shape[1])])
    denom=np.linalg.norm((arr-center)@basis,axis=1).mean()
    codes={}
    for t in list(anchors)+list(query):
        if t==CONTROL or t not in raw:
            codes[t]=np.zeros(basis.shape[1],dtype=np.float32)
        else:
            a=raw[t].astype(float)
            v=(a/np.linalg.norm(a)-center)@basis/denom
            codes[t]=v.astype(np.float32)
    return codes,dict(n_pc=basis.shape[1],n_anchors=len(keep),mean_train_norm=float(denom),
                      explained=float((s[:basis.shape[1]]**2).sum()/(s**2).sum()))

def prepare():
    from biowm.o07_sclambda import read_embeddings
    from biowm.o03_b_state import read_graph,GO_SHA256
    assets=RUN.parent/"models"/"pretrained"
    gpath=assets/"B14/author_prior/data/graphs/go/go_top_50.csv"
    r1=read(RUN/"O03/b-untargeted-v1/B15-h100/fit-spec.json")
    r2=read(RUN/"O07/b-whole-v1/B15-30epoch-h100-matched/fit-spec.json")
    assert r1["embedding_sha256"]==r2["embedding_sha256"]
    g1=read(RUN/"O03/b-untargeted-v1/B13-go-h100/fit-spec.json")
    g2=read(RUN/"O07/b-whole-v1/B12-h100/fit-spec.json")
    assert g1["go_graph_sha256"]==g2["go_graph_sha256"]==GO_SHA256
    table=assets/"B15"/r1["embedding_asset"]
    targets=set()
    splits={}
    for key,folds in KEYS.items():
        for k in folds:
            _,train,_,panels,_,sha=pooled.data(key,k)
            test=sorted(set(panels[0]["targets"].astype(str)))
            assert not set(train)&set(test)
            assert set().union(*(set(p["targets"].astype(str)) for p in panels))==set(test)
            splits[key,k]=(train,test,sha)
            targets.update([*train,*test])
    targets.discard(CONTROL)
    genes,published=read_embeddings(table,r1["embedding_sha256"],targets)
    graph=read_graph(gpath,targets)
    nodes=sorted(targets.union(*(set(v) for v in graph.values())))
    pos={g:i for i,g in enumerate(nodes)}
    go={}
    for t in sorted(targets):
        row=graph.get(t,{})
        if not row: continue
        vec=np.zeros(len(nodes),dtype=float)
        for n,value in row.items(): vec[pos[n]]=value
        if not np.linalg.norm(vec)>0: continue
        # Half of the squared length on the target, half on weighted GO neighbors.
        vec/=np.linalg.norm(vec)
        vec[pos[t]]=1.
        go[t]=vec
    info=dict(go_file=str(gpath.relative_to(assets)),go_sha256=GO_SHA256,
              gene_file=str(table.relative_to(assets)),gene_sha256=r1["embedding_sha256"],
              gene_table_rows=published,gene_dim=3072,go_dim=len(nodes),
              method="L2 normalization then centered training-only PCA, at most 32 components. Missing or control uses zero. No groups dropped.")
    ROOT.mkdir(exist_ok=True)
    save(ROOT/"sources.json",info)
    rows=[]
    for (key,k),(train,test,sha) in splits.items():
        for kind,features in [("go",go),("gene",genes)]:
            mapping,meta=project(features,train,test)
            train_miss=sorted(set(train)-{CONTROL}-features.keys())
            test_miss=sorted(set(test)-features.keys())
            keys=train+test
            folder=ROOT/"encodings"/kind/key
            folder.mkdir(parents=True,exist_ok=True)
            np.savez(folder/f"{k}.npz",names=keys,codes=np.stack([mapping[t] for t in keys]))
            row=dict(kind=kind,key=key,fold=k,train=len(set(train)-{CONTROL}),query=len(test),
                  missing_train=" ".join(train_miss),missing_query=" ".join(test_miss),
                  n_mapped_query=len(test)-len(test_miss),n_distinct_query=len({mapping[t].tobytes() for t in test}),
                  manifest_sha256=sha,encoding_sha256=digest(folder/f"{k}.npz"),**meta)
            rows.append(row)
            save(folder/f"{k}.json",row)
            print(kind,key,k,"dims",meta["n_pc"],"missing",train_miss,test_miss,"distinct",row["n_distinct_query"],"/",len(test),flush=True)
    write("coverage.csv",rows)

def write(name,rows):
    path=ROOT/name
    temp=path.with_suffix(".partial")
    with temp.open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)

def folder(a,k):
    return ROOT/a.kind/f"run{a.rep}"/a.method/a.key/str(k)

def predict(a,k,out):
    start=time.monotonic()
    fit,train,roles,panels,_,sha=pooled.data(a.key,k)
    enc=ROOT/"encodings"/a.kind/a.key
    meta=read(enc/f"{k}.json")
    assert sha==meta["manifest_sha256"] and digest(enc/f"{k}.npz")==meta["encoding_sha256"]
    with np.load(enc/f"{k}.npz",allow_pickle=False) as z:
        codes=dict(zip(z["names"].astype(str),z["codes"],strict=True))
    def cov(t):
        return np.r_[0.,1.,codes[t]].astype(np.float32)
    labels=fit["targets"].astype(str)
    pairs=[(fit["controls"][labels==t],fit["expression"][labels==t],cov(t)) for t in train]
    seed=SEED+k+(a.rep-1)*100000
    adapter=importlib.import_module(a.method+"_adapter")
    print("start",a.method,a.kind,a.key,k,a.rep,len(pairs),flush=True)
    f=adapter.fit(pairs,1000,128,seed,256,out)
    train_end=time.monotonic()
    controls=np.concatenate([p["controls"] for p in panels])
    lab=np.concatenate([p["targets"] for p in panels]).astype(str)
    assert not set(lab)&set(train)
    pred=np.empty_like(controls,dtype="f")
    for i,t in enumerate(sorted(set(lab)),1):
        mask=lab==t
        pred[mask]=f(controls[mask],cov(t))
        if i%10==0: print("inferred",i,"targets",flush=True)
    assert np.isfinite(pred).all()
    np.save(out/"pred.npy",pred,allow_pickle=False)
    stats=dict(method=a.method,fold=k,key=a.key,seed=seed,batch=128,width=256,steps=1000,groups=len(pairs),
              predicted_shape=list(pred.shape),vocabulary=train,conditioning=a.kind,budgets=pooled.DATA[a.key][3],
              negative_fraction=float((pred<0).mean()),training_seconds=train_end-start,predict_seconds=time.monotonic()-train_end,
              wall_seconds=time.monotonic()-start,pred_sha256=digest(out/"pred.npy"),manifest_sha256=sha,
              encoding_sha256=meta["encoding_sha256"],adapter_sha256=digest(Path(adapter.__file__)),
              runner_sha256=digest(Path(__file__)))
    stats["backend"]=f.stats if a.method=="devo" else read(out/"cellflow_train.json")
    save(out/"run.json",stats)
    print("predicted",round(stats["wall_seconds"],2),flush=True)

def summarize():
    rows=[]; overview=[]
    for kind in KINDS:
        for method in ("devo","cellflow"):
            for key,folds in KEYS.items():
                group=[]
                for rep in range(1,4):
                    for k in folds:
                        d=ROOT/kind/f"run{rep}"/method/key/str(k)
                        base=P/"runs"/f"run{rep}"/method/key/str(k)
                        run,stat=read(d/"run.json"),read(d/"metrics.json")
                        original,ref=read(base/"run.json"),read(base/"metrics.json")
                        assert stat["archive_control_check"]==ref["archive_control_check"]=="PASS"
                        assert digest(d/"pred.npy")==stat["pred_sha256"]==run["pred_sha256"]
                        for field in ("seed","width","batch","steps","manifest_sha256","adapter_sha256"):
                            assert run[field]==original[field]
                        assert stat["scores"]["control"]==ref["scores"]["control"]
                        q=stat["scores"]["model"]; z=ref["scores"]["model"]
                        group.append(dict(prior=kind,method=method,key=key,rep=rep,fold=k,seed=run["seed"],
                            auc=q,unknown_auc=z,improvement=z-q,zero=stat["curves"]["model"][0],
                            unknown_zero=ref["curves"]["model"][0],control=ref["scores"]["control"],
                            affine=ref["scores"]["affine"]))
                rows.extend(group)
                vals=[mean(r["auc"] for r in group if r["rep"]==i) for i in range(1,4)]
                overview.append(dict(prior=kind,method=method,key=key,folds=len(folds),seeds=3,
                    **{field:mean(r[field] for r in group) for field in ("auc","unknown_auc","improvement","zero","unknown_zero","control","affine")},
                    seed_sd=stdev(vals)))
    assert len(rows)==108
    write("folds.csv",rows); write("summary.csv",overview)
    print("verified",len(rows))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","predict","score","summarize"])
    p.add_argument("method",nargs="?",choices=["devo","cellflow"])
    p.add_argument("kind",nargs="?",choices=KINDS)
    p.add_argument("key",nargs="?",choices=KEYS)
    p.add_argument("rep",nargs="?",type=int,choices=[1,2,3])
    a=p.parse_args()
    if a.action=="prepare": prepare()
    elif a.action=="summarize": summarize()
    else:
        for k in KEYS[a.key]:
            out=folder(a,k)
            out.mkdir(parents=True,exist_ok=True)
            if a.action=="predict":
                if (out/"run.json").exists():
                    run=read(out/"run.json")
                    assert run["pred_sha256"]==digest(out/"pred.npy") and run["encoding_sha256"]==digest(ROOT/"encodings"/a.kind/a.key/f"{k}.npz")
                    continue
                predict(a,k,out)
                gc.collect()
            else: pooled.score(a,k,out)
