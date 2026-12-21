"""Rescore the six role permutations of each O08 treatment-well triplet.

The treatment well, its frozen matched DMSO sample, and its prediction always
move together. Only the designated support outcomes correct a prediction.
These repeated views are a sensitivity analysis of the same experimental
units. They do not increase the number of held-out combinations or donors.
"""
import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import diagnostics as d
import numpy as np
from scipy.spatial.distance import cdist

X = Path(__file__).resolve().parent
ROLES = ("query", "support-1", "support-2")
ORDERS = {"".join("Q12"[i] for i in p): p for p in permutations(range(3))}
SCOPES = {"original": ("Q12",), "fixed_query": ("Q12", "Q21"), "all_six": tuple(ORDERS)}
MEASURES = ("auc", "budget_0", "budget_1", "budget_2")
METHODS = {"devo": 3, "cellflow": 3, "extratrees": 1, "rbf_krr": 1}
NATIVE = {"cpa": ("F227", "B11"), "state": ("F228", "B13")}


def check(test, label):
    if not test:
        raise ValueError(label)


def close(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10, equal_nan=False, err_msg=str(label))


def energy(x, y, within_x):
    return max(0.0, float(2 * cdist(x, y).mean() - within_x - cdist(y, y).mean()))


class Panel:
    """Prepare all group indices once, separately within each training split."""
    def __init__(self, k, data, detail=None):
        self.k = k
        fit, vocab, panels, load, self.manifest = data(k)
        labels = fit["conditions"]
        self.panels = panels
        self.training_mean = fit["training_mean"] if "training_mean" in fit else fit["expression"].mean(0)
        self.vocab = list(vocab)
        seen = set("+".join(labels).split("+")) - {"DMSO"}
        check(set(vocab) == seen, f"fold {k}: vocabulary differs from training constituents")
        self.arms = sorted(set(panels[0]["conditions"]))
        check(len(panels) == 3 and self.arms and not set(self.arms) & set(labels), "Invalid held-out arms")
        self.sizes = [len(p["conditions"]) for p in panels]
        self.cuts = np.cumsum(self.sizes)[:-1]
        self.truth = [load(role+"-truth")["expression"] for role in ROLES]
        self.indices, self.wells, self.meta = {}, {}, {}
        self.strata, self.unseen = {}, {}
        train_wells = set(fit["wells"])
        detail = detail or {}
        train_ids = set(detail.get("training_cell_ids", ()))
        evaluation = detail.get("evaluation_points", {})
        treated, cells = set(), set()
        for a in self.arms:
            parts = a.split("+")
            check(len(set(parts)) == len(parts) == 2, f"Expected pair: {a}")
            novel = sorted(set(parts)-seen)
            self.strata[a] = ("two_seen", "one_unseen", "two_unseen")[len(novel)]
            self.unseen[a] = "+".join(novel)
        for i, (role, p, y) in enumerate(zip(ROLES, panels, self.truth, strict=True)):
            check(set(p["conditions"]) == set(self.arms) and len(p["wells"]) == len(y), role)
            check(y.shape == p["controls"].shape and np.isfinite(y).all() and np.isfinite(p["controls"]).all(), role)
            point = evaluation.get(role, {})
            ids = point.get("cell_ids", [])
            if ids:
                check(len(set(ids)) == len(ids) == len(y) and not (set(ids) & (cells | train_ids)),
                      f"{k}/{role}: duplicate, training or reused treated cells")
                cells.update(ids)
            ctrl_ids = point.get("controls", [])
            if ctrl_ids:
                check(len(ctrl_ids) == len(y), f"{k}/{role}: wrong control sample size")
            for a in self.arms:
                idx = np.flatnonzero(p["conditions"] == a)
                wells = set(p["wells"][idx])
                check(len(wells) == 1 and not (wells & (train_wells | treated)),
                      f"{k}/{a}/{role}: require one distinct non-training treatment well")
                treated.update(wells)
                self.indices[a, i] = idx
                self.wells[a, i] = str(next(iter(wells)))
                ctrl_well = str(point.get("control_well", ""))
                overlap = len({ctrl_ids[j] for j in idx} & train_ids) if ctrl_ids and train_ids else None
                self.meta[a, i] = dict(query_control_well=ctrl_well,
                    query_control_well_in_fit=int(ctrl_well in train_wells) if ctrl_well else None,
                    query_control_overlap_cells=overlap)
        x = fit["expression"].astype(float)
        design = d.combo.encode(labels, vocab)
        delta = x - x[labels == "DMSO"].mean(0)
        coef = np.linalg.solve(design.T @ design + 1e-3*np.eye(len(vocab)), design.T @ delta)
        self.control = np.concatenate([p["controls"].astype(float) for p in panels])
        # combo.encode only emits columns for constituents in this fold's training vocabulary.
        self.affine = self.control + np.concatenate([d.combo.encode(p["conditions"], vocab) @ coef for p in panels])

    def score(self, pred_path, *, method, replicate=1, seed=None):
        y = pred_path if isinstance(pred_path, np.ndarray) else np.load(pred_path, allow_pickle=False)
        check(y.shape == self.control.shape and np.isfinite(y).all(), f"Invalid predictions for {method}/{self.k}")
        predictions = np.split(y, self.cuts)
        rows = []
        for a in self.arms:
            truth = [self.truth[i][self.indices[a, i]] for i in range(3)]
            pred = [predictions[i][self.indices[a, i]] for i in range(3)]
            residual = [(x-z).mean(0) for x, z in zip(truth, pred, strict=True)]
            within = [cdist(x, x).mean() for x in truth]
            scores = {}
            for name, (q, s1, s2) in ORDERS.items():
                # Keep the original dtype through support correction (float32
                # for the models, float64 for control and affine).
                for support in ((), (s1,), (s1, s2)):
                    tag = q, tuple(sorted(support))
                    if tag not in scores:
                        adjusted = (pred[q] + np.mean([residual[i] for i in support], axis=0)
                                    if support else pred[q])
                        scores[tag] = energy(truth[q], adjusted, within[q])
                b0, b1, b2 = scores[q, ()], scores[q, (s1,)], scores[q, tuple(sorted((s1, s2)))]
                rows.append(dict(fold=self.k, combination=str(a), stratum=self.strata[a],
                    unseen_components=self.unseen[a], method=method, replicate=replicate, seed=seed,
                    order=name, query_well=self.wells[a,q], support_1_well=self.wells[a,s1],
                    support_2_well=self.wells[a,s2], query_cells=len(truth[q]), **self.meta[a,q],
                    auc=(b0+2*b1+b2)/4, budget_0=b0, budget_1=b1, budget_2=b2))
        return rows


def score_fold(k, data, pred_path, *, method, replicate=1, seed=None, detail=None):
    """Use any combo.data-compatible loader and Q, S1, S2 concatenated predictions."""
    panel = Panel(k, data, detail)
    return panel.score(pred_path, method=method, replicate=replicate, seed=seed)


def verify(rows, ref, label):
    """Check the original order by arm before accepting any alternate order."""
    original = sorted((r for r in rows if r["order"] == "Q12"), key=lambda r: r["combination"])
    names = [r["combination"] for r in original]
    points = ref["budgets"]
    check([p["budget"] for p in points] == [0, 1, 2], label)
    check(all(sorted(p["energy_distance_by_arm"]) == names for p in points), label)
    expected = np.array([[p["energy_distance_by_arm"][a] for p in points] for a in names])
    actual = np.array([[r[m] for m in MEASURES[1:]] for r in original])
    close(actual, expected, label)
    close(actual.mean(0), [p["energy_distance"] for p in points], label)
    close(np.mean([r["auc"] for r in original]), ref["budget_auc"], label)
    return float(np.abs(actual-expected).max())


def reference(metrics, name):
    return dict(budget_auc=metrics["scores"][name], budgets=[
        dict(budget=i, energy_distance=e, energy_distance_by_arm=q)
        for i, (e, q) in enumerate(zip(metrics["curves"][name], metrics["queries"][name], strict=True))])


def read_native(panel, method):
    fid, code = NATIVE[method]
    base = X/"legacy_endpoint"/"cache"/fid/str(panel.k)
    run = d.read(base/"run.json")
    record = run["bindings"]
    check((run["status"], record["id"], record["fold"], record["code"]) ==
          ("predicted", fid, panel.k, code), str(base))
    check(record["manifest_sha256"] == panel.manifest and d.sha(base/"pred.npy") == run["pred_sha256"], str(base))
    path = (d.pilot.RUN/record["checkpoint"]).with_suffix(".metrics.json")
    check(d.sha(path) == record["metrics_sha256"], str(path))
    result = panel.score(base/"pred.npy", method=method, seed=record["seed"])
    error = verify(result, d.read(path)["scores"][code], str(base))
    return result, dict(fold=panel.k, method=method, replicate=1, manifest_sha256=panel.manifest,
                        pred_sha256=run["pred_sha256"], verified_arms=len(panel.arms),
                        max_abs_error=error, baseline_check="separate", status="PASS")


def predictions(k, method, rep, loco):
    if loco:
        return X/"o08_loco"/"runs"/f"run{rep}"/method/str(k)
    root = d.P/"runs"/f"run{rep}" if method in d.METHODS else X/"additional"/"runs"
    return root/method/"E_O08"/str(k)


def native_score(panel, y):
    # New LOCO folds have no prior scores. Independently check Q12 against
    # the benchmark's unmodified O08 scorer using the same frozen matrices.
    from biowm.o08_cpa import evaluate
    pairs = iter(zip(panel.panels, np.split(y, panel.cuts), strict=True))

    def frozen(observed):
        expected, prediction = next(pairs)
        for tag in ("wells", "conditions", "controls"):
            np.testing.assert_array_equal(expected[tag], observed[tag])
        return prediction

    ref = evaluate(X/"o08_loco", panel.k, frozen, panel.training_mean)["B11"]
    check(next(pairs, None) is None, "Native scorer did not consume all three roles")
    return ref


def collect(panel, loco):
    k = panel.k
    controls = {m: panel.score(getattr(panel, m), method=m) for m in ("control", "affine")}
    rows = controls["control"] + controls["affine"]
    close([[r["budget_1"], r["budget_2"]] for r in controls["control"]],
          [[r["budget_1"], r["budget_2"]] for r in controls["affine"]], "Fixed shifts cancel at positive budgets")
    if loco:
        check(all(r["query_control_overlap_cells"] == 0 for r in rows), f"LOCO {k} reuses training controls")
        baseline_error = max(verify(controls[m], native_score(panel, getattr(panel, m)), m) for m in controls)
    audits = []
    for method, n in METHODS.items():
        seeds = set()
        for rep in range(1, n+1):
            base = predictions(k, method, rep, loco)
            run = d.read(base/"run.json")
            check((run["method"], run["fold"], run["manifest_sha256"]) == (method, k, panel.manifest), str(base))
            check(run.get("vocabulary", panel.vocab) == panel.vocab, str(base))
            check(run["pred_sha256"] == d.sha(base/"pred.npy"), str(base))
            check(run["seed"] not in seeds, f"Duplicate training seed {base}")
            seeds.add(run["seed"])
            y = np.load(base/"pred.npy", allow_pickle=False)
            check(run["predicted_shape"] == list(y.shape), str(base))
            block = panel.score(y, method=method, replicate=rep, seed=run["seed"])
            if loco:
                arm, = panel.arms
                check((run["combination"], run["stratum"], run["replicate"]) == (arm, panel.strata[arm], rep), str(base))
                check(run["seed"] == d.pilot.SEED+k+(rep-1)*100000, str(base))
                error = max(verify(block, native_score(panel, y), str(base)), baseline_error)
            else:
                metrics = d.read(base/"metrics.json")
                check((run["key"], metrics["method"], metrics["key"], metrics["fold"]) ==
                      ("E_O08", method, "E_O08", k), str(base))
                check(metrics["pred_sha256"] == run["pred_sha256"] and metrics["archive_control_check"] == "PASS", str(base))
                error = max(verify(values, reference(metrics, name), str(base)+"/"+name)
                            for name, values in dict(model=block, **controls).items())
            audits.append(dict(fold=k, method=method, replicate=rep, manifest_sha256=panel.manifest,
                pred_sha256=run["pred_sha256"], verified_arms=len(panel.arms),
                max_abs_error=error, baseline_check="PASS", status="native_scorer" if loco else "archived_scores"))
            rows.extend(block)
    if not loco:
        for method in NATIVE:
            block, audit = read_native(panel, method)
            rows.extend(block)
            audits.append(audit)
    return rows, audits


def by(rows, fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    return groups


def mean_score(rows):
    return np.array([[r[m] for m in MEASURES] for r in rows]).mean(0)


def fields(v):
    return dict(zip(MEASURES, v, strict=True))


def reports(rows):
    """Average rotations and seeds within each arm, then average arms within
    fold and folds equally. Replicate dispersion is across complete seed means.
    """
    arm_rows, fold_rows, tables, single_orders = [], [], [], []
    for scope, orders in {**SCOPES, **{o: (o,) for o in ORDERS}}.items():
        subset = [r for r in rows if r["order"] in orders]
        arms = []
        for (k, a, s, m, rep), records in by(subset, ("fold", "combination", "stratum", "method", "replicate")).items():
            check(sorted(r["order"] for r in records) == sorted(orders), (k, a, m, rep, scope))
            arms.append(dict(fold=k, combination=a, stratum=s, method=m, replicate=rep, **fields(mean_score(records))))
        if scope in SCOPES:
            for (k, a, s, m), records in by(arms, ("fold", "combination", "stratum", "method")).items():
                arm_rows.append(dict(scope=scope, fold=k, combination=a, stratum=s, method=m,
                                     n_seeds=len(records), **fields(mean_score(records))))
        for stratum in ["all"] + sorted({r["stratum"] for r in arms}):
            selected = [r for r in arms if stratum == "all" or r["stratum"] == stratum]
            expected = {(r["fold"], r["combination"]) for r in selected}
            for (m,), records in by(selected, ("method",)).items():
                reps = by(records, ("replicate",))
                check(len(reps) == METHODS.get(m, 1), (scope, stratum, m))
                seeds, folds = [], set()
                for (rep,), members in reps.items():
                    check({(r["fold"], r["combination"]) for r in members} == expected, (scope, stratum, m, rep))
                    per_fold = []
                    for (k,), values in by(members, ("fold",)).items():
                        folds.add(k)
                        v = mean_score(values)
                        per_fold.append(v)
                        if scope in SCOPES:
                            fold_rows.append(dict(scope=scope, stratum=stratum, fold=k, method=m, replicate=rep,
                                                  n_combinations=len(values), **fields(v)))
                    seeds.append(np.mean(per_fold, 0))
                item = dict(scope=scope, stratum=stratum, method=m, n_folds=len(folds), n_combinations=len(expected),
                            n_orders=len(orders), n_seeds=len(reps), **fields(np.mean(seeds, axis=0)),
                            seed_sd=np.std(np.asarray(seeds)[:, 0], ddof=1) if len(reps)>1 else None,
                            combo_equal_auc=mean_score(records)[0])
                (tables if scope in SCOPES else single_orders).append(item)
    for table in (tables, single_orders):
        for group in by(table, ("scope", "stratum")).values():
            lookup = {r["method"]: r["auc"] for r in group}
            for r in group:
                r.update(affine_minus_model=lookup["affine"]-r["auc"],
                         control_minus_model=lookup["control"]-r["auc"])
    return dict(combinations=arm_rows, folds=fold_rows, summary=tables, permutations=single_orders)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loco", action="store_true", help="Use the separate 25-fold leave-one-combination-out runs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the archived loaders")
    if args.loco:
        import o08_loco
        data, root, dest = o08_loco.data, X/"o08_loco", X/"o08_loco"/"rotation"
        expected = [1]*25
    else:
        data, root, dest = d.combo.data, d.combo.DATA, X/"o08_rotation"
        expected = [6, 7, 7]
    dest = args.output or dest
    spec = d.read(root/"run-spec.json")
    rows, audits, seen = [], [], set()
    check(set(spec["folds"]) == {str(k) for k in range(1, len(expected)+1)}, "Unexpected O08 split IDs")
    for k, count in enumerate(expected, 1):
        detail = spec["folds"][str(k)]
        panel = Panel(k, data, detail)
        check(len(panel.arms) == count and not seen.intersection(panel.arms), f"Unexpected arms in {k}")
        seen.update(panel.arms)
        if args.loco:
            check(panel.strata[panel.arms[0]] == detail["stratum"], f"Wrong stratum in {k}")
        else:
            check(set(panel.arms) == set(detail["scored_two_seen_combinations"]), f"Wrong arms in {k}")
            check(all(panel.meta[a,0]["query_control_overlap_cells"] == 0 for a in panel.arms), f"Query controls in fit {k}")
        block, checks = collect(panel, args.loco)
        rows.extend(block)
        audits.extend(checks)
        print("verified", k, "combinations", len(panel.arms), "predictions", len(checks), flush=True)
    tables = reports(rows)
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in dict(rotations=rows, checks=audits, **tables).items():
        d.write_table(dest/f"{name}.csv", records)
    unique = [r for r in rows if r["method"] == "control" and r["order"] in ("Q12", "1Q2", "2Q1")]
    check(len(unique) == 3*len(seen), "Missing treatment wells")
    check(all(r["query_control_overlap_cells"] is not None for r in unique), "Missing DMSO overlap audit")
    d.write_json(dest/"audit.json", dict(status="PASS", design="LOCO" if args.loco else "archived_threefold",
        folds=len(expected), combinations=len(seen), treatment_wells=len(unique), prediction_files=len(audits),
        by_stratum={s: len({r["combination"] for r in group}) for (s,), group in by(unique, ("stratum",)).items()},
        rotations=len(rows), orders=list(ORDERS), scopes=SCOPES,
        treated_wells_with_some_matched_control_cells_in_fit=sum(r["query_control_overlap_cells"]>0 for r in unique),
        max_original_abs_error=max(r["max_abs_error"] for r in audits),
        script_sha256=d.sha(Path(__file__)), spec_sha256=d.sha(root/"run-spec.json"),
        scoring="Per-arm energy distance. AUC weights 1/4, 1/2, 1/4. Equal arms within fold, equal folds.",
        interpretation="The six assignments reuse the same three measured wells. They are not independent trials. "
                       "Q12 is the original order. Fixed-query averages Q12 and Q21. "
                       "Each treated well retains its original DMSO sample when rotated. "
                       "The original support controls may overlap training controls.",
        unseen="Only the training vocabulary enters combo.encode. Any unseen constituent has no dedicated column."))
    print("PASS", dest, "max discrepancy", max(r["max_abs_error"] for r in audits), flush=True)


if __name__ == "__main__":
    main()
