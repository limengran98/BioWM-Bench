"""S02 schedule exclusion and forecast-vote controls. M03 separate exploratory replay."""
from collections import defaultdict
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from biowm import bergen, bergen_benchmark as bb, s02_benchmark as s02, s02_models
from biowm.registry import Registry
from biowm.trajectory_models import ForecastWindow
from scripts.icml_followup import minute_votes
from . import forecast, timing
from .common import BASE, write, read, OUT


def s02_sensitivity():
    cfg, fs = s02_models.load_frozen(timing.ROOT/"a1-binary-v1", BASE/"data/manifests/S02.json",4)
    rows = []
    official = {r["field"]: r for r in read(OUT/"s02_fields.csv") if r["policy"]=="schedule"}
    # Same trajectory objective as the A1 controls, then use the paper's peak voting rule.
    for fold, parts, mu, sd, _ in forecast.scheduled():
        train = [f for f in fs if f.replicate != fold]
        test = [f for f in fs if f.replicate == fold]
        beta = forecast.fit(parts, mu, sd, 15, 0)
        linear, _, programs = timing.train(train, mu, sd)
        by_program = {}
        for f in test:
            if f.program not in by_program:
                clean = [g for g in train if g.program != f.program]
                assert clean and all(g.replicate != fold for g in clean)
                m,s = s02.fit_scale(clean)
                b,_,_ = timing.train(clean, m, s)
                by_program[f.program] = (b["schedule"],len(clean))
            b,n = by_program[f.program]
            x = timing.features(f,mu,sd)
            choices = {"original":timing.direct(x,linear["schedule"]),
                       "exclude_program":timing.direct(x,b)}
            window, y, origin = timing.field_data(f,mu,sd)
            raw = window.observations.numpy()
            actions = window.actions.numpy()[:,:,0]
            d, _ = forecast.design(raw, actions)
            for method, weights in beta.items():
                pred = (d[method] @ weights).reshape(y.shape)
                choices[method+"_vote"] = minute_votes(pred.argmax(-1),origin).argmax(-1)
            counts, peaks = timing.labels(y,origin)
            for policy, chosen in choices.items():
                hits = counts[np.arange(len(chosen)),chosen].sum()
                if policy=="original":
                    assert int(official[f.file_id]["hits"]) == hits
                rows.append(dict(fold=fold,field=f.file_id,policy=policy,
                                 train_fields=n if policy=="exclude_program" else len(train),
                                 program_seen=int(f.program in programs),hits=hits,peaks=peaks.sum()))
    write("s02_sensitivity.csv",rows)


def m03_groups(examples, window):
    members = defaultdict(list)
    for i,(req,_) in enumerate(examples):
        colony = req.example_id.rsplit("/",2)[0]
        members[colony,req.origin].append(i)
    out = {}
    for key, ids in members.items():
        plan = window.actions[ids,:,0].numpy()
        assert (plan==plan[0]).all()
        z = window.observations[ids].numpy().astype(float)
        means = np.nansum(z,0) / np.isfinite(z).sum(0).clip(1)
        out[key] = (ids, np.r_[1.,plan[0],means.ravel()])
    return out


def m03_labels(values, visible):
    ok = np.isfinite(values).all(1) & visible
    masked = np.where(np.isfinite(values),values,-np.inf)
    p = masked.argmax(1)
    top = masked.max(1)
    ok &= (p>0) & (p<5) & ((masked==top[:,None]).sum(1)==1)
    ok &= top >= np.maximum(masked[:,0],masked[:,-1]) + .25
    return (abs(p[ok,None]-np.arange(6))<=1).sum(0),int(ok.sum())


def m03_fit(groups, window, truth, channel):
    total = defaultdict(int)
    xs, ys, ns = [], [], []
    for (col,_),(ids,x) in groups.items():
        votes,n = m03_labels(truth[ids,:,channel],window.observed[ids,-1,channel].numpy())
        if n:
            xs.append(x)
            ys.append(votes/n)
            ns.append((col,n))
            total[col] += n
    weights = np.sqrt([n/total[c] for c,n in ns])[:,None]
    x,y = np.stack(xs)*weights, np.stack(ys)*weights
    return {key:np.linalg.lstsq(x[:,:p],y,rcond=None)[0]
            for key,p in (("fixed",1),("schedule",15),("schedule_history",31))}


@torch.inference_mode()
def m03():
    torch.set_num_threads(1)
    reg = Registry.load()
    root = BASE/"runs/M03/a1-v1"
    records = []
    for fold in (1,2,3):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"split.json"
            frozen = json.loads((root/f"fold-{fold}.json").read_text())
            frozen["acquisition_manifest"] = str(forecast.DATA/"M03.json")
            path.write_text(json.dumps(frozen))
            train,test = [list(bergen.adapter().examples(path,"A1",bergen.VARIANT,part))
                          for part in ("train","test")]
        center,scale = bb.standardize(train)
        w, labels = bb.pack(train,center,scale)
        inp,y = bb.pack(test,center,scale)
        train_groups, test_groups = m03_groups(train,w), m03_groups(test,inp)
        fits = [m03_fit(train_groups,w,labels.numpy(),c) for c in (0,1)]
        preds = {}
        for method in bb.ARCHITECTURES:
            ck = torch.load(root/f"{method}.fold-{fold}.pt",map_location="cpu",weights_only=True)
            np.testing.assert_allclose([ck["feature_center"],ck["feature_scale"]],[center,scale],rtol=1e-5)
            model = reg.initialize_trajectory(method,observations=2,actions=1,outputs=2)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            torch.manual_seed(20261215+fold)
            np.random.seed(20261215+fold)
            batches = [ForecastWindow(inp.observations[ix],inp.observed[ix],inp.actions[ix],inp.times)
                       for ix in torch.arange(len(test)).split(bb.BATCH_SIZE)]
            preds[method] = torch.cat([model(b)["point"] for b in batches]).numpy()
            assert np.isfinite(preds[method]).all()
        for (col,origin),(ids,x) in test_groups.items():
            for c,name in enumerate(bergen.FEATURES):
                visible = inp.observed[ids,-1,c].numpy()
                if not visible.any():
                    continue
                choices = {k:timing.direct(x[None,:],b)[0] for k,b in fits[c].items()}
                for method,p in preds.items():
                    peaks = p[ids,:,c][visible].argmax(1)
                    choices[method] = (abs(peaks[:,None]-np.arange(6))<=1).sum(0).argmax()
                votes,n = m03_labels(y[ids,:,c].numpy(),visible)
                for k,choice in choices.items():
                    records.append(dict(fold=fold,channel=name,colony=col,origin=origin,policy=k,
                                        frame=choice+1,origins=visible.sum(),peaks=n,hits=votes[choice]))
        print("M03",fold,len(records),flush=True)
    write("m03_timing.csv",records)


if __name__ == "__main__":
    import sys
    for case in sys.argv[1:] or ["M03","S02"]:
        {"S02":s02_sensitivity, "M03":m03}[case]()
