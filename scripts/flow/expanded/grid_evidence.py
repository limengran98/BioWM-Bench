"""Export the 60 inner and 60 outer Devo evaluations used for Table B1."""
import math
import scaling as s

def inventory():
    rows=[]
    for key,folds in s.PANELS.items():
        for k in folds:
            for size,(width,steps) in s.GRID.items():
                location=s.model_dir("devo",key,k,size)
                iv=s.audit_inner("devo",key,k,size)
                p=location/"outer"
                ov=s.audit_outer("devo",key,k,size,p)
                metrics=s.read(p/"metrics.json")
                assert metrics["archive_control_check"]=="PASS"
                assert metrics["pred_sha256"]==ov["pred_sha256"]
                assert (metrics["method"],metrics["key"],metrics["fold"])==("devo",key,k)
                scores=metrics["scores"]
                assert all(math.isfinite(float(v)) and float(v)>=0 for v in [iv["error"],*scores.values()])
                rows.append(dict(method="devo",key=key,fold=k,size=size,width=width,steps=steps,seed=s.seed(key,k),
                    inner="verified",outer="verified",inner_error=iv["error"],outer_error=scores["model"],
                    matched=scores["persistence" if key.startswith("B") else "control"],affine=scores["affine"],
                    inner_sha256=iv["pred_sha256"],outer_sha256=ov["pred_sha256"],
                    reused=int((p/"reused.json").exists()),outer_seconds=ov["wall_seconds"]))
    assert len(rows)==60 and sum(q["reused"] for q in rows)==12
    s.csv_rows(s.ROOT/"attempts.csv",rows)

if __name__=="__main__":
    assert __debug__
    inventory()
