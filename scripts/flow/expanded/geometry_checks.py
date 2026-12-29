"""Audit all fixed-centroid comparisons. Only aggregate distances are written."""
from collections import defaultdict
import csv
from statistics import mean
from pathlib import Path
from scipy.spatial.distance import cdist
import numpy as np
from scripts.reconstruction.geometry import endpoints
from scripts.reconstruction.common import OUT,read


def main():
    target=Path(__file__).resolve().parent/"specificity_ext"
    target.mkdir(exist_ok=True)
    cases=[]
    chunks=defaultdict(list)
    for src,names,fold,_,x,y in endpoints():
        x=x.astype(float)
        y=y.astype(float)
        center=x.mean(0,keepdims=True)
        xx=cdist(x,x).mean()
        yy=cdist(y,y).mean()
        xy=cdist(x,y).mean()
        my=cdist(center,y).mean()
        same_mean=2*my-yy
        cloud=2*xy-xx-yy
        net=same_mean-cloud
        group=chunks[src,names,str(fold)]
        assert abs(net-(xx-2*(xy-my)))<1e-10 and xy>=my-1e-10
        row=dict(source=src,ids=names,fold=fold,query=len(group)+1,
                within=xx,penalty=2*(xy-my),net=net,matched_point=same_mean,matched_cloud=cloud)
        cases.append(row)
        group.append(row)
    assert len(cases)==1271 and len(chunks)==15
    for name,cols in [("energy_terms.tsv",("within","penalty","net")),("geometry.csv",("matched_point","matched_cloud"))]:
        for r in read(OUT/name,"\t" if name.endswith("tsv") else ","):
            data=chunks[r["source"],r["ids"],r["fold"]]
            assert len(data)==int(r["queries"])
            for c in cols:
                np.testing.assert_allclose(mean(x[c] for x in data),float(r[c]),atol=1e-9,rtol=1e-8)
            if "queries_favor_cloud" in r:
                assert sum(x["net"]>0 for x in data)==int(r["queries_favor_cloud"])
    with (target/"fixed_centroid.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,list(cases[0]))
        w.writeheader()
        w.writerows(cases)
    print("PASS",len(cases),sum(r["net"]>0 for r in cases),min(r["net"] for r in cases))


if __name__=="__main__": main()
