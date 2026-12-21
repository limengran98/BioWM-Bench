"""Apply the exact same six diagnostic scores to all added outer predictions."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
import diagnostics as d
import scaling as s

X = Path(__file__).resolve().parent

def locate(key, k):
    for method in ("extratrees", "rbf_krr"):
        yield "additional", method, method, 1, X/"additional"/"runs"/method/key/str(k)
    for method in d.METHODS:
        if key in ("E_O03", "E_O07novel"):
            for kind in ("go", "gene"):
                for rep in (1, 2, 3):
                    yield "priors", method+"_"+kind, method, rep, X/"priors"/kind/f"run{rep}"/method/key/str(k)
        if method=="devo" and key in s.PANELS:
            for size in s.GRID:
                yield "scaling", method+"_"+size, method, 1, s.model_dir(method,key,k,size)/"outer"

def run():
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("--require-complete", action="store_true")
    a=p.parse_args()
    dest=X/"extra_diag"
    (dest/"cache").mkdir(parents=True, exist_ok=True)
    checks=Counter()
    expected=Counter()
    def records(key,k):
        for category,tag,method,rep,path in locate(key,k):
            expected[category]+=1
            if not (path/"metrics.json").is_file():
                continue
            meta=d.read(path/"run.json")
            m=d.read(path/"metrics.json")
            assert m["archive_control_check"]=="PASS", path
            for doc in (meta,m):
                assert (doc["method"],doc["key"],doc["fold"])==(method,key,k), path
            assert d.sha(path/"pred.npy")==meta["pred_sha256"]==m["pred_sha256"]
            if category=="additional":
                assert meta["adapter_sha256"]==d.sha(X/"additional.py")
            else:
                assert meta["adapter_sha256"]==d.sha(d.SRC/(method+"_adapter.py"))
                assert meta["seed"]==meta["backend"]["seed"]
            if category=="priors":
                assert meta["encoding_sha256"]==d.sha(X/"priors"/"encodings"/meta["conditioning"]/key/f"{k}.npz")
                assert meta["runner_sha256"]==d.sha(X/"priors.py")
            if category=="scaling":
                assert (meta["width"],meta["steps"])==s.GRID[path.parent.name]
            checks[category]+=1
            yield path,rep,{**meta,"method":tag},m
    source=[Path(__file__),Path(d.__file__),Path(s.__file__)]+[Path(module.__file__) for module in
            (d.pilot,d.combo,d.donors,d.guide,d.imaging,d.plates,d.pooled)]
    hashes={f.name:d.sha(f) for f in source}
    version=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    rows=[]
    saved=d.records
    try:
        d.records=records
        for key,folds in d.EXPECTED.items():
            for k in folds:
                rows.extend(d.replay(key,k,dest,version,False))
    finally:
        d.records=saved
    assert expected=={"additional":122,"priors":108,"scaling":60}
    summary=d.summarize(rows)
    assert sum(checks.values())*6==len(rows)
    if a.require_complete:
        assert checks==expected and len(summary)==336,(checks,expected,len(summary))
    d.write_table(dest/"folds.csv",rows)
    d.write_table(dest/"summary.csv",summary)
    d.write_json(dest/"audit.json",dict(verified=checks,expected=expected,complete=checks==expected,
                 hashes=hashes,numpy=d.np.__version__,scipy=d.scipy.__version__,summary_rows=len(summary)))
    print("Verified",dict(checks),"of",dict(expected),flush=True)

if __name__=="__main__":
    run()
