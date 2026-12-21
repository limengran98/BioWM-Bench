"""Frozen B, C, D: affine shifts of matched controls with budget-matched updates."""
from statistics import mean
import json
from pathlib import Path
import numpy as np
import torch

from biowm.o02_benchmark import file_sha256, population_distance as energy, SEED
from biowm import o04_pulse_models as pulse, o10_benchmark as donor
from biowm import o09_feedback as feedback, o09_learning_replay as replay
from biowm.metrics import budget_auc
from .common import BASE, write, archive

RUN = BASE / "runs"
REF = {(r["id"],r["unit"]):float(r["reference"]) for r in archive()
       if r["task_id"] in {"B","C"} and r["series"] in {"主结果","校正后"}}


def check(path, value):
    if file_sha256(path) != value:
        raise ValueError(f"Input checksum mismatch: {path}")


def doc(path):
    return json.loads(path.read_text())


def auc(curve, budgets):
    return budget_auc(list(zip(budgets, curve, strict=True)), max_budget=budgets[-1])


def record(ids, fold, reference, curves, budgets):
    frozen = auc(reference, budgets)
    for i in ids:
        np.testing.assert_allclose(frozen, REF[f"F{i}", str(fold)], rtol=2e-5, atol=2e-7)
    return [dict(ids=" ".join(f"F{i}" for i in ids), fold=fold, control=name, auc=auc(v,budgets),
                 start=v[0], final=v[-1], budgets=" ".join(map(str,budgets)),
                 energies=" ".join(map(str,v))) for name,v in {"published":reference,**curves}.items()]


def shift_function(fit, label, setting):
    # Fit only on the training partition. No gene or dose metadata outside the protocol.
    y, groups = fit["expression"].astype(float), fit[label]
    if setting == "combo":
        vocabulary = sorted(set("+".join(groups).split("+")) - {"DMSO"})
        def encode(tags):
            return np.asarray([[float(drug in tag.split("+")) for drug in vocabulary] for tag in tags])
        x = encode(groups)
        delta = y - y[groups == "DMSO"].mean(0)
        coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 1e-3, x.T @ delta)
        return lambda tags: encode(tags) @ coef
    delta = y - fit["controls"]
    if setting == "known":
        by_target = {k:delta[groups == k].mean(0) for k in set(groups)}
        return lambda tags: np.stack([by_target[k] for k in tags])
    return lambda tags: delta.mean(0)


def pooled(path, setting, ids):
    root = RUN / path
    spec = doc(root / "run-spec.json")
    tag = "conditions" if setting == "combo" else "targets"
    budgets = spec.get("budgets", [0,1,2])
    out = []
    for f, detail in spec["folds"].items():
        if setting != "O03":
            ptr = doc(root / f"dataset-fold-{f}.json")
            check(root / "run-spec.json", ptr["input_spec_sha256"])
        def get(role):
            name = f"fold-{f}.{role}.npz"
            check(root / name, detail["matrices"][role] if setting == "O03" else ptr["matrix_sha256"][name])
            with np.load(root / name) as obj:
                return dict(obj)
        fit = get("fit")
        apply = shift_function(fit, tag, setting)
        def load(role):
            x = get(role+"-inputs")
            vehicle = x["controls"].astype(float)
            base = np.broadcast_to(fit["training_mean"], vehicle.shape).astype(float)
            predictors = dict(mean=base, control=vehicle, affine=vehicle+apply(x[tag]))
            return x[tag], get(role+"-truth")["expression"].astype(float), predictors
        labels, y, est = load("query")
        arms = sorted(set(labels))
        if setting in {"O03","novel"}:
            assert not set(arms).intersection(fit[tag])
        residuals = {k:{g:[] for g in arms} for k in est}
        curves = {k:[] for k in [*est, "static_mean"]}
        for b in budgets:
            if b:
                names, obs, pred = load(f"support-{b}")
                assert set(arms) <= set(names)
                for name, v in pred.items():
                    for g in arms:
                        mask = names == g
                        residuals[name][g].append((obs[mask] - v[mask]).mean(0))
            for name in curves:
                errors = []
                for g in arms:
                    take = labels == g
                    p = est["mean" if name=="static_mean" else name][take]
                    if b and name != "static_mean":
                        p = p + np.mean(residuals[name][g], axis=0)
                    errors.append(energy(y[take], p))
                curves[name].append(mean(errors))
        ref = {"O03":"control","novel":"mean"}.get(setting, "static_mean")
        out.extend(record(ids, f, curves[ref], curves, budgets))
    return out


def duration():
    root = RUN / "O04/b-pulse-duration-v1"
    spec = doc(root/"run-spec.json")
    out = []
    for f, info in spec["folds"].items():
        pointer = doc(root/f"dataset-fold-{f}.json")
        check(root/"run-spec.json", pointer["spec_sha256"])
        def get(role):
            name = f"fold-{f}.{role}.npz"
            check(root/name, pointer["arrays"][name])
            with np.load(root/name) as data:
                return dict(data)
        train = get("fit")
        days = info["days_by_well"]
        assert not any(days[k]==int(f) for k in train)
        rng = np.random.default_rng(SEED+int(f))
        ctrl = np.concatenate([v[rng.choice(len(v),pulse.CELLS//2,replace=False)]
                               for k,v in train.items() if not days[k]])
        ref = np.concatenate([v for k,v in train.items() if days[k]]).mean(0)
        base = np.concatenate([v for k,v in train.items() if not days[k]]).mean(0)
        x = np.array([days[k] for k in train],dtype=float)
        y = np.stack([v.mean(0)-base for v in train.values()])
        shift = int(f)*(x @ y)/(x @ x)
        estimates = dict(mean=np.broadcast_to(ref,ctrl.shape),control=ctrl,affine=ctrl+shift)
        truth = get("withheld")
        curves = {}
        for name,pred in estimates.items():
            vals = [pulse.scores_for_query(pred,q,s,truth)["curve"] for q,s in info["support_by_query"].items()]
            curves[name] = [mean(row[b]["energy_distance"] for row in vals) for b in pulse.BUDGETS]
        out.extend(record([219,220], f, curves["mean"], curves, pulse.BUDGETS))
    return out


def donors():
    root = RUN / "O10/b-controlled-donor-v1"
    spec = doc(root/"run-spec.json")
    out = []
    for fold in spec["folds"]:
        train = donor.load_matrix(root,fold,"fit")
        test = donor.load_matrix(root,fold,"test")
        shift = (train - train[:, :1]).mean(axis=(0,2))
        mu = train[:,1:].mean(axis=(0,1,2))
        budgets = spec["eligible_support_budgets"]
        curves = {k:[] for k in ["mean","control","affine"]}
        for y in test:
            ctrl = np.broadcast_to(y[0], y.shape)
            for k, p in dict(mean=np.broadcast_to(mu,y.shape),control=ctrl,affine=ctrl+shift[:,None,:]).items():
                values = []
                for b in budgets:
                    idx = spec["support_condition_indices"][:b]
                    delta = (y[idx]-p[idx]).mean(axis=(0,1)) if b else 0
                    values.append(mean(energy(y[q], np.maximum(0,p[q]+delta)) for q in spec["query_condition_indices"]))
                curves[k].append(values)
        curves = {k:np.mean(v,0) for k,v in curves.items()}
        out.extend(record([233,234],fold["fold"],curves["mean"],curves,budgets))
    return out


def tahoe_inputs(folder, fold):
    ptr = doc(RUN / "O09" / folder / f"fold-{fold}.json")
    folder = Path(ptr["reference_fold_inputs"])
    check(folder/"run-spec.json",ptr["reference_fold_sha256"])
    spec = doc(folder/"run-spec.json")
    assert spec["query_plate"] == ptr["plate"]
    check(folder/"inputs.npz",spec["input_sha256"])
    check(Path(ptr["fit_vehicle_matrix"]),ptr["fit_vehicle_sha256"])
    with np.load(ptr["fit_vehicle_matrix"]) as a, np.load(folder/"inputs.npz") as m:
        fit = a["vehicle"].astype(float)
        data = {key:arr.astype(float) for key,arr in m.items()}
    assert len(fit) == len(spec["groups"])
    # One translation per training condition, applied to fresh query/feedback controls.
    delta = np.stack([(data[f"{i}_fit"] - row).mean(0) for i,row in enumerate(fit)])
    return ptr,spec,data,delta


def plates():
    out = []
    for sub,ids in [("all-eligible",[229,231]),("known",[230,232])]:
        for f in range(1,15):
            ptr,spec,a,delta = tahoe_inputs(f"b13-state-{sub}-plate-v1", f)
            assert spec["query_plate"] != spec["support_plate"]
            curves = {}
            for name, shifts in [("control",np.zeros_like(delta)),("affine",delta)]:
                errs = []
                for i,d in enumerate(shifts):
                    pred = a[f"{i}_query_controls"] + d
                    support = a[f"{i}_support"] - a[f"{i}_support_controls"] - d
                    errs.append([energy(a[f"{i}_query"], pred+b*support.mean(0)) for b in [0,1]])
                curves[name] = np.mean(errs,0)
            out.extend(record(ids,f,curves["control"],curves,[0,1]))
    return out


def feedback_and_order():
    out, order_rows = [], []
    for f in range(1,15):
        ptr,spec,a,delta = tahoe_inputs("d-model-learning-b11-v1",f)
        feedback.check_partition(spec)
        check(Path(ptr["selection_plan"]),ptr["selection_plan_sha256"])
        plan = doc(Path(ptr["selection_plan"]))["folds"][ptr["plate"]]
        gs = plan["groups"]
        assert gs == [i for i,g in enumerate(spec["groups"]) if g["cohort"] == "query"]
        assert plan["schedules"] == json.loads(json.dumps(replay.schedules(ptr["plate"],gs)))
        for name,shifts in [("control",np.zeros_like(delta)),("affine",delta)]:
            pairs = {role:[] for role in ("query","feedback_1","feedback_2","retention")}
            def pair(i,role):
                key = f"{i}_{role}"
                return torch.from_numpy(a[key]),torch.from_numpy(a[key+"_controls"]+shifts[i])
            for i,g in enumerate(spec["groups"]):
                for role in g["measured"]:
                    pairs[role].append(pair(i,role))
            scores = feedback.curves(pairs,"cpu",len(spec["genes"]))
            if name=="control":
                np.testing.assert_allclose(scores["frozen"]["query_budget_auc"],REF["F235",str(f)],rtol=1e-6)
            for policy,v in scores.items():
                out.append(dict(fold=f,base=name,policy=policy,auc=v["query_budget_auc"],
                                retention_final=v["points"][-1]["retention_energy"],
                                **{f"b{p['budget']}":p["query_energy"] for p in v["points"]}))
            for key,order in plan["schedules"].items():
                res = replay.score_order(order,gs,lambda i,n:pair(i,f"feedback_{n}"),
                                         {i:pair(i,"query") for i in gs})
                order_rows.append(dict(fold=f,base=name,order=key,auc=res["query_budget_auc"],
                                       **{f"b{p['budget']}":p["query_energy"] for p in res["points"]}))
    write("tahoe_C.csv",out)
    write("tahoe_D.csv",order_rows)


if __name__ == "__main__":
    import sys
    torch.set_num_threads(1)
    jobs = {"O03":lambda:pooled("O03/b-untargeted-v1","O03",range(212,219)),
            "O04":duration, "O07known":lambda:pooled("O07/b-whole-known-target-v1","known",[221,224]),
            "O07novel":lambda:pooled("O07/b-whole-v1","novel",[222,223,225,226]),
            "O08":lambda:pooled("O08/b-combinations-v1","combo",[227,228]),
            "O09":plates,"O10":donors}
    for name in sys.argv[1:] or [*jobs,"CD"]:
        if name=="CD":
            feedback_and_order()
        else:
            write(f"transfer_{name}.csv",jobs[name]())
        print(name, "done", flush=True)
