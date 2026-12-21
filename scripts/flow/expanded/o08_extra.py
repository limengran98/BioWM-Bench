"""Paired comparison with the added nonlinear controls on the same 20 combinations."""
import json
import numpy as np
import o08_detail as a

def main():
    names,folds,cube,_=a.read()
    models=("extratrees","rbf_krr")
    more=np.empty((len(names),2,4))
    for i,method in enumerate(models):
        for k in a.FOLDS:
            path=a.HERE/"additional"/"runs"/method/"E_O08"/str(k)
            m=json.loads((path/"metrics.json").read_text())
            assert m["archive_control_check"]=="PASS"
            assert m["pred_sha256"]==a.hashlib.sha256((path/"pred.npy").read_bytes()).hexdigest()
            index=np.flatnonzero(folds==k)
            for member,role in ((2,"affine"),(3,"control"),(4,"model")):
                q=m["queries"][role]
                assert all(sorted(p)==[names[j] for j in index] for p in q)
                pts=np.array([[p[names[j]] for p in q] for j in index])
                vals=np.column_stack((pts@[.25,.5,.25],pts))
                a.close(vals.mean(0),[m["scores"][role],*m["curves"][role]])
                if member<4:
                    a.close(vals,cube[index,member,0])
                else:
                    more[index,i]=vals
    x=np.concatenate((cube.mean(2),more),axis=1)
    a.MODELS=(*a.MODELS,*models)
    a.PAIRS=((0,4),(1,4),(0,5),(1,5))
    results=list(a.stats(x,folds).values())
    a.write("nonlinear_comparisons.csv",results)
    a.write("nonlinear_combinations.csv",[dict(fold=folds[i],combination=name,**a.columns(x[i])) for i,name in enumerate(names)])
    for r in results:
        if r["metric"]=="auc": print(r,flush=True)

if __name__=="__main__":
    main()
