"""Replicate the two missing seeds with immutable data draws and evaluation rules."""
import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

X=Path(__file__).resolve().parent
P=X.parent
sys.path.insert(0,str(P/"src"))
from pilot import digest,save

SPECS={
    "B_O01":("replicate",[480,600]),"B_O02":("replicate",[60,120]),
    "B_O04":("replicate",[5760,7200]),"B_O06":("replicate",[360,960]),
    "B_O03":("guide",[1,2]),"B_M04":("imaging",[1,2]),
    "E_O03":("pooled",range(1,7)),"E_O07novel":("pooled",range(1,4)),
    "E_O07known":("pooled",[1]),"E_O10":("donors",range(1,4)),
    "E_O09known":("plates",range(1,15)),"E_O09all":("plates",range(1,15))}

def run(a):
    name,folds=SPECS[a.key]
    os.environ.pop("CF_MULTI",None)
    module=importlib.import_module(name)
    if a.key=="B_O06": module.DATA[a.key]="O06/a2-endpoint-pool-v1"
    offset=(a.rep-1)*100000
    a.width=256
    a.steps=3600 if a.key=="E_O10" else 1000
    a.batch=128
    a.seed_offset=offset
    if a.action=="predict":
        adapter=importlib.import_module(a.method+"_adapter")
        original_fit=adapter.fit
    failed=[]
    for k in folds:
        k=int(k)
        out=P/"runs"/f"run{a.rep}"/a.method/a.key/str(k)
        refdir=P/"runs/run1"/a.method/a.key/str(k)
        reference=json.loads((refdir/"run.json").read_text())
        seed=reference["seed"]+offset
        def check():
            run=json.loads((out/"run.json").read_text())
            assert run["seed"]==run["backend"]["seed"]==seed
            assert run["pred_sha256"]==digest(out/"pred.npy")
            for field in ("key","fold","method","width","batch","steps","adapter_sha256","manifest_sha256","predicted_shape"):
                assert run[field]==reference[field],field
            return run
        try:
            if a.action=="predict":
                if (out/"run.json").exists():
                    check()
                    continue
                out.mkdir(parents=True,exist_ok=True)
                # Offset model initialization, training and generative draws only.
                # All original query subsamples are selected independently of the training seed.
                def fit(pairs,steps,batch,old_seed,width,directory):
                    assert old_seed==(seed if name=="replicate" else reference["seed"])
                    return original_fit(pairs,steps,batch,seed,width,directory)
                def write(path,d):
                    if path.name=="run.json":
                        d["seed"]=seed
                        d["grid_sha256"]=digest(Path(__file__))
                        d["data_seed"]=reference["seed"]
                    save(path,d)
                module.save=write
                adapter.fit=fit
                if name=="replicate": module.predict(a,a.key,k,out)
                else: module.predict(a,k,out)
                check()
                gc.collect()
            else:
                run=check()
                if not (out/"metrics.json").exists():
                    if name=="replicate": module.evaluate(a,a.key,k,out)
                    else: module.score(a,k,out)
                metrics=json.loads((out/"metrics.json").read_text())
                assert metrics["pred_sha256"]==run["pred_sha256"] and metrics["archive_control_check"]=="PASS"
                orig=json.loads((refdir/"metrics.json").read_text())
                for field in orig["scores"]:
                    if field!="model":
                        assert abs(orig["scores"][field]-metrics["scores"][field])<1e-8
            print("PASS",a.action,a.rep,a.method,a.key,k,flush=True)
        except Exception:
            failed.append(k)
            traceback.print_exc()
    if failed: raise RuntimeError(f"failed folds {failed}")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["predict","score"])
    parser.add_argument("method",choices=["devo","cellflow"])
    parser.add_argument("rep",type=int,choices=[2,3])
    parser.add_argument("key",choices=SPECS)
    run(parser.parse_args())
