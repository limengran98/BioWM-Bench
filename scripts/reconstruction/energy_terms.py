"""Check the manuscript's fixed-centroid identity on every benchmark query."""
from statistics import mean
from scipy.spatial.distance import cdist
import numpy as np
from .common import read, OUT, groups
from .geometry import endpoints


def run():
    terms = []
    for source, ids, fold, _, ctrl, y in endpoints():
        x = ctrl.astype(float)
        w = cdist(x, x).mean()
        extra = 2 * (cdist(x, y).mean() - cdist(x.mean(0, keepdims=True), y).mean())
        assert extra >= -1e-10
        terms.append(dict(source=source, ids=ids, fold=fold, within=w, penalty=extra, net=w-extra))
    rows=[]
    by_group = groups(terms, 'source','ids','fold')
    for old in read(OUT/'geometry.csv'):
        g = by_group[old['source'],old['ids'],old['fold']]
        assert len(g)==int(old['queries'])
        row = {k:old[k] for k in ('source','ids','fold','queries')}
        row.update({k:mean(r[k] for r in g) for k in ('within','penalty','net')})
        row['queries_favor_cloud']=sum(r['net']>0 for r in g)
        np.testing.assert_allclose(row['net'],float(old['matched_point'])-float(old['matched_cloud']),atol=1.e-8)
        rows.append(row)
    import csv
    with (OUT / 'energy_terms.tsv').open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    for (s,ids),g in groups(rows,'source','ids').items():
        print(s,ids,*(round(mean(r[k] for r in g),5) for k in ('within','penalty','net')),
              sum(r['queries_favor_cloud'] for r in g),sum(int(r['queries']) for r in g))


if __name__=='__main__':
    run()
