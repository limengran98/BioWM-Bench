"""At zero support, vary centroid and spread separately on the mean-reference B tasks.

The translated control cloud can have negative coordinates. This is an energy
distance diagnostic in the scoring space, not a proposed biological prediction.
"""
import numpy as np
from .transfer import RUN, check, doc, energy, pulse, donor, SEED
from .common import OUT, read, write, groups


def endpoints():
    for source,path,label,ids in [
            ("O07","b-whole-known-target-v1","targets","F221 F224"),
            ("O07","b-whole-v1","targets","F222 F223 F225 F226"),
            ("O08","b-combinations-v1","conditions","F227 F228")]:
        root = RUN / source / path
        for f in doc(root/"run-spec.json")["folds"]:
            hashes = doc(root/f"dataset-fold-{f}.json")["matrix_sha256"]
            def arrays(role):
                p = root / f"fold-{f}.{role}.npz"
                check(p,hashes[p.name])
                with np.load(p) as data:
                    return dict(data)
            m = arrays("fit")["training_mean"]
            q = arrays("query-inputs")
            truth = arrays("query-truth")["expression"]
            for k in sorted(set(q[label])):
                take=q[label]==k
                yield source, ids, f, m, q["controls"][take], truth[take]
    root = RUN/"O04/b-pulse-duration-v1"
    for f,detail in doc(root/"run-spec.json")["folds"].items():
        for role in ("fit","withheld"):
            p = root/f"fold-{f}.{role}.npz"
            check(p,doc(root/f"dataset-fold-{f}.json")["arrays"][p.name])
        with np.load(root/f"fold-{f}.fit.npz") as obj:
            train = dict(obj)
        days = detail["days_by_well"]
        rng = np.random.default_rng(SEED+int(f))
        ctrl = np.concatenate([v[rng.choice(len(v),pulse.CELLS//2,replace=False)]
                               for k,v in train.items() if not days[k]])
        mu = np.concatenate([v for k,v in train.items() if days[k]]).mean(0)
        with np.load(root/f"fold-{f}.withheld.npz") as obj:
            for q in detail["support_by_query"]:
                yield "O04","F219 F220",f,mu,ctrl,obj[q]
    root = RUN/"O10/b-controlled-donor-v1"
    spec = doc(root/"run-spec.json")
    for fold in spec["folds"]:
        mu = donor.load_matrix(root,fold,"fit")[:,1:].mean(axis=(0,1,2))
        for obs in donor.load_matrix(root,fold,"test"):
            for q in spec["query_condition_indices"]:
                yield "O10","F233 F234",str(fold["fold"]),mu,obs[0],obs[q]


def run():
    samples = []
    for source, ids, f, m, ctrl, y in endpoints():
        ctrl = ctrl.astype(float)
        center = ctrl.mean(0)
        shifted = m + (ctrl-center)
        samples.append(dict(source=source,ids=ids,fold=f,
                            train_point=energy(y,np.broadcast_to(m,y.shape)),
                            train_cloud=energy(y,shifted),
                            matched_point=energy(y,np.broadcast_to(center,y.shape)),
                            matched_cloud=energy(y,ctrl),negative=np.mean(shifted<0)))
    ref = {(r["id"],r["fold"]):r for r in read(OUT/"budget_groups.csv") if r["stage"]=="zero"}
    rows = []
    for (s,ids,f),g in groups(samples,"source","ids","fold").items():
        row = {k:float(np.mean([r[k] for r in g])) for k in list(g[0])[3:]}
        for rid in ids.split():
            for key,col in [("train_point","published"),("matched_cloud","control")]:
                np.testing.assert_allclose(row[key],float(ref[rid,f][col]),rtol=1e-5)
        rows.append(dict(source=s,ids=ids,fold=f,queries=len(g),**row))
    write("geometry.csv",rows)
    for k,g in groups(rows,"ids").items():
        print(k,[round(np.mean([r[c] for r in g]),4) for c in list(g[0])[4:]])


if __name__=="__main__":
    run()
