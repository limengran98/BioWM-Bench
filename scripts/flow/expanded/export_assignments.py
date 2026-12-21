"""Export anonymous zero-support products for joint, paired label permutations."""
from collections import defaultdict
import csv
import json
import hashlib
import numpy as np
import specificity_ext as s


def main():
    base=s.DEST
    with (base/"runs.csv").open(encoding="utf-8-sig",newline="") as f:
        records=list(csv.DictReader(f))
    verified={(r["key"],r["method"],int(r["fold"]),int(r["replicate"])):r for r in records}
    assert len(verified)==len(records)==392
    archive=s.inputs.rows()
    matrices={}
    for key,ids in s.IDS.items():
        if key=="E_O04": continue
        for k in s.d.EXPECTED[key]:
            metric=archive[ids[0],k]
            fold=s.d.make_fold(key,k)
            info=dict(manifest=fold.manifest,shape=fold.control.shape)
            fingerprints={}
            for method,n in s.METHODS.items():
                series=defaultdict(list)
                for rep in range(1,n+1):
                    ref=verified[key,method,k,rep]
                    run,old,p=s.completed(key,k,method,rep,info)
                    assert ref["check"]=="PASS" and ref["pred_sha256"]==run["pred_sha256"]
                    budget,queries=next(iter(s.predictions(key,k,metric,p)))
                    assert budget==0
                    contexts=defaultdict(list)
                    for q in queries: contexts[q.context].append(q)
                    for j,group in enumerate(contexts.values()):
                        if len(group)<2: continue
                        truth=np.stack([x.truth.mean(0) for x in group])
                        y=truth-truth.mean(0)
                        arms=[np.stack([x.predictions[m].mean(0)-x.control.mean(0)
                                        for x in group]) for m in ("model","shifted")]
                        product=np.stack([(arm-arm.mean(0))@y.T for arm in arms])
                        assert np.isfinite(product).all()
                        fp=hashlib.sha256(y.tobytes()+product[1].tobytes()).hexdigest()
                        assert fingerprints.setdefault(j,fp)==fp
                        series[j].append(product)
                for j,items in series.items():
                    assert len(items)==n
                    matrices[f"{key}.{method}.{k}.{j}"]=np.stack(items)
            print(key,k,len(fingerprints),flush=True)
    names=set(m.split(".")[0]+"."+m.split(".")[1] for m in matrices)
    assert len(names)==28
    p=base/"additional_products.npz"
    tmp=p.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**matrices)
    tmp.replace(p)
    print("PASS",len(matrices),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Run with assertions enabled")
    main()
