"""O07 new targets: isolate information outside the directly targeted readouts."""
import numpy as np
from .inputs import rows,doc
from .panels import panels
from .score import write,identification


def main():
    out=[]
    for (i,f),metric in rows().items():
        if i not in (222,223,225,226):continue
        spec=doc(metric.parent.parent/"run-spec.json")["folds"][str(f)]
        b,group=next(iter(panels(i,f,metric)))
        assert b==0 and {q.label for q in group}==set(spec['heldout_targets'])
        mask=~np.isin(spec["features"],spec["heldout_targets"])
        observed=np.stack([q.truth.mean(0) for q in group])
        predicted=np.stack([q.predictions["model"].mean(0)-q.control.mean(0) for q in group])
        for region,cols in [("all",np.ones_like(mask)),("untargeted_features",mask),("targeted_features",~mask)]:
            y=observed[:,cols]
            x=predicted[:,cols]
            r=identification(y-y.mean(0),x)
            out.append(dict(id=f"F{i}",fold=f,targets=len(group),region=region,features=int(cols.sum()),
                            **{k:v for k,v in r.items() if k!='rank'}))
    write("target_mask",out)


if __name__=="__main__":main()
