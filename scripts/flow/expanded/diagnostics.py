"""Replay BioWM B/E outputs on frozen data, without fitting any models.

raw and clipped differ only in the last operation before scoring, after the
original support update. E_O04 and E_O10 originally clip. SW1 is the average
exact 1-D Wasserstein-1 distance on 32 fixed Gaussian unit directions. mean_l2
is the Euclidean distance between the two sample means. All metrics use the
same groups, weights, budget nodes and normalized trapezoids as energy.
"""
import argparse
from collections import Counter, defaultdict
import csv
import functools
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import scipy
from scipy.spatial.distance import cdist, pdist

P = Path(__file__).resolve().parents[1]
SRC = P / "src" if (P / "src/pilot.py").exists() else P
sys.path.insert(0, str(SRC))
import pilot
import combo
import donors
import guide
import imaging
import plates
import pooled

pilot.DATA["B_O06"] = "O06/a2-endpoint-pool-v1"
EXPECTED = {"B_M04": [1, 2], "B_O01": [480, 600], "B_O02": [60, 120],
            "B_O03": [1, 2], "B_O04": [5760, 7200], "B_O06": [360, 960],
            "E_O03": range(1, 7), "E_O04": range(1, 6), "E_O07known": [1],
            "E_O07novel": [1, 2, 3], "E_O08": [1, 2, 3], "E_O09known": range(1, 15),
            "E_O09all": range(1, 15), "E_O10": [1, 2, 3]}
METHODS = ("devo", "cellflow")
METRICS = ("energy_distance", "sw1", "mean_l2")
MODES = ("raw", "clipped")
CLIPPED = {"E_O04", "E_O10"}
RNG_SEED, DIRECTIONS = 20261227, 32
sha = pilot.digest


@functools.lru_cache(None)
def directions(d):
    v = np.random.default_rng(RNG_SEED + d).standard_normal((d, DIRECTIONS))
    return v / np.linalg.norm(v, axis=0)


@functools.lru_cache(None)
def intervals(n, m):
    # Merge the breakpoints of two empirical quantile functions in integer
    # arithmetic. Unequal sample sizes occur on the imaging and guide panels.
    grid = np.union1d(np.arange(n + 1) * m, np.arange(m + 1) * n)
    return grid[:-1] // m, grid[:-1] // n, np.diff(grid) / (n * m)


class Target:
    def __init__(self, x):
        self.x = np.asarray(x, dtype=float)
        n, d = self.x.shape
        assert n and d and np.isfinite(self.x).all()
        self.proj = directions(d)
        self.q = np.sort(self.x @ self.proj, axis=0)
        self.mu = self.x.mean(0)
        self.within = 2 * pdist(self.x).sum() / n**2

    def compare(self, y):
        m = len(y)
        assert m and y.ndim == 2 and y.shape[1] == self.x.shape[1]
        energy = max(0., 2 * cdist(self.x, y).mean() - self.within - 2 * pdist(y).sum() / m**2)
        q = np.sort(y @ self.proj, axis=0)
        if m == len(self.x):
            sw1 = np.abs(q - self.q).mean()
        else:
            i, j, w = intervals(len(self.x), m)
            sw1 = w @ np.abs(self.q[i] - q[j]).mean(1)
        return energy, sw1, np.linalg.norm(self.mu - y.mean(0))

    def both(self, values):
        y = np.asarray(values, dtype=float)
        assert np.isfinite(y).all()
        raw = self.compare(y)
        return raw, self.compare(np.maximum(y, 0.)) if np.any(y < 0) else raw


class Fold:
    """The transform returns one ordered collection of query clouds per budget."""
    def __init__(self, manifest, truth, control, affine, transform, budgets=(), weights=None):
        self.manifest = manifest
        self.control, self.affine = control, affine
        self.transform, self.budgets = transform, budgets
        self.targets = [Target(t) for t in truth]
        self.weights = weights
        assert control.shape == affine.shape and self.targets
        if weights is not None:
            assert len(weights) == len(self.targets) and np.isclose(sum(weights), 1.)

    def evaluate(self, p):
        assert p.shape == self.control.shape and np.isfinite(p).all()
        values = []
        for clouds in self.transform(p):
            groups = [t.both(y) for t, y in zip(self.targets, clouds, strict=True)]
            values.append(np.average(groups, axis=0, weights=self.weights))
        curve = np.asarray(values)
        assert curve.shape == (len(self.budgets) or 1, 2, 3) and np.isfinite(curve).all()
        if self.budgets:
            scores = np.average((curve[:-1] + curve[1:]) / 2, axis=0, weights=np.diff(self.budgets))
        else:
            scores = curve[0]
        return dict(scores=scores.tolist(), curves=curve.tolist())


def population(key, k):
    if key == "B_M04":
        from biowm.m04_population import SCORED_CELLS
        train, scale, trials = imaging.data(k)
        t = np.array([h for _, _, h in train])
        rate = t @ np.stack([y.mean(0)-x.mean(0) for x, y, _ in train]) / (t @ t)
        x, y, affine, wells = [], [], [], []
        for origin, h, ob, rng in trials:
            target = ob.value[0]
            idx = rng.choice(len(target), min(len(target), SCORED_CELLS), replace=False)
            x.append(origin)
            y.append(target[idx] / scale)
            affine.append(origin + rate*h)
            wells.append(ob.independent_unit_id)
        x = np.stack(x)
        with np.load(imaging.CACHE / f"{k}.npz", allow_pickle=False) as cache:
            np.testing.assert_array_equal(cache["initial"], x)
            np.testing.assert_array_equal(cache["scale"], scale)
            np.testing.assert_array_equal(cache["requested"], [trial[1] for trial in trials])
        count = Counter(wells)
        days = Counter(w.split("_", 1)[0] for w in count)
        weights = [1/(len(days)*days[w.split("_", 1)[0]]*count[w]) for w in wells]
        return Fold(sha(imaging.PATH), y, x, np.stack(affine), lambda p: [p], weights=weights)
    if key == "B_O03":
        groups, counts, load, manifest = guide.data(k)
        x, indices = guide.sample(k, groups, counts, load("query_origin"))
        fit0, fit1, truth = load("fit_origin"), load("fit_target"), load("truth")
        velocity = np.mean([(fit1[g].mean(0)-fit0[g].mean(0))/6 for g in groups], axis=0)
        y = [truth[g][idx] for g, idx in zip(groups, indices, strict=True)]
        return Fold(manifest, y, x, x + 12*velocity, lambda p: [p])
    info, load, manifest = pilot.read_fold(key, k)
    _, x, _, _, _ = pilot.inputs(key, k)
    t = np.array(info["train_minutes"])
    fit = load("fit")
    means = np.stack([fit[f"t{i}"].mean(0, dtype=float) for i in t])
    rate = (t - t.mean()) @ means / ((t - t.mean())**2).sum()
    truth = load("truth")["expression"]
    assert x.shape == (32, *truth.shape)
    return Fold(manifest, [truth]*len(x), x, x + rate*(k-max(t)), lambda p: [p])


def pulse(k):
    info, load, manifest = pilot.read_fold("E_O04", k)
    _, x, _, _, _ = pilot.inputs("E_O04", k)
    fit, truth = load("fit"), load("withheld")
    days, order = info["days_by_well"], info["support_by_query"]
    base = np.concatenate([v for w, v in fit.items() if not days[w]]).mean(0)
    t = np.array([days[w] for w in fit], dtype=float)
    diffs = np.stack([v.mean(0)-base for v in fit.values()])
    shift = k*(t @ diffs)/(t @ t)
    assert set(order) == set(truth) and all(q not in s and len(set(s)) == 2 for q, s in order.items())

    def transform(p):
        mu = p[0].mean(0)
        for b in (0, 1, 2):
            yield [p[0] + (np.mean([truth[w].mean(0)-mu for w in s[:b]], 0) if b else 0.)
                   for s in order.values()]
    return Fold(manifest, [truth[q] for q in order], x, x + shift, transform, [0, 1, 2])


def donor(k):
    spec, _, load, manifest = donors.data(k)
    fit, test = load("fit"), load("test")
    budgets, support = spec["eligible_support_budgets"], spec["support_condition_indices"]
    q = spec["query_condition_indices"]
    ctrl = np.broadcast_to(test[:, :1], test.shape)
    shift = (fit-fit[:, :1]).mean((0, 2))
    truth = [row[i] for row in test for i in q]

    def transform(p):
        for b in budgets:
            clouds = []
            for target, pred in zip(test, p, strict=True):
                idx = support[:b]
                correction = (target[idx]-pred[idx]).mean((0, 1)) if b else 0.
                clouds.extend(pred[q] + correction)
            yield clouds
    return Fold(manifest, truth, ctrl, ctrl + shift[None, :, None, :], transform, budgets)


def plate(key, k):
    desc, spec, vehicle, load = plates.files(key, k)
    fit, qc, sc, truth, obs = load("fit", "query_controls", "support_controls", "query", "support")
    ctrl = np.stack([qc, sc], 1)
    shift = (fit-vehicle).mean(1, keepdims=True)

    def transform(p):
        p = p.astype(float, copy=False)
        return [p[:, 0], p[:, 0] + (obs-p[:, 1]).mean(1, keepdims=True)]
    return Fold(sha(desc), truth, ctrl, ctrl + shift[:, None], transform, spec["budgets"])


def transfer(key, k):
    if key == "E_O08":
        fit, vocab, panels, load, manifest = combo.data(k)
        roles, budgets, tag = combo.ROLES, [0, 1, 2], "conditions"
        design = combo.encode(fit[tag], vocab)
        expr = fit["expression"].astype(float)
        delta = expr - expr[fit[tag] == "DMSO"].mean(0)
        coef = np.linalg.solve(design.T @ design + 1e-3*np.eye(len(vocab)), design.T @ delta)
        shifts = [combo.encode(p[tag], vocab) @ coef for p in panels]
    else:
        fit, _, roles, panels, load, manifest = pooled.data(key, k)
        budgets, tag = pooled.DATA[key][3], "targets"
        delta = fit["expression"].astype(float) - fit["controls"]
        if key == pooled.KNOWN:
            by_target = {g: delta[fit[tag] == g].mean(0) for g in set(fit[tag])}
            shifts = [np.stack([by_target[g] for g in p[tag]]) for p in panels]
        else:
            shifts = [delta.mean(0)]*len(panels)
    ctrl = [p["controls"].astype(float) for p in panels]
    affine = np.concatenate([v+d for v, d in zip(ctrl, shifts, strict=True)])
    cuts = np.cumsum([len(x) for x in ctrl])[:-1]
    truth = [load(r+"-truth")["expression"] for r in roles]
    if key != "E_O08":
        truth = [arr.astype(float) for arr in truth]
    arms = sorted(set(panels[0][tag]))
    indices = [[np.flatnonzero(p[tag] == g) for g in arms] for p in panels]
    assert all(len(idx) for row in indices for idx in row)

    def transform(p):
        if key != "E_O08":
            p = p.astype(float, copy=False)
        parts = np.split(p, cuts)
        init = [parts[0][idx] for idx in indices[0]]
        yield init
        updates = [[] for _ in arms]
        for j in range(1, len(budgets)):
            for u, idx in zip(updates, indices[j], strict=True):
                u.append((truth[j][idx]-parts[j][idx]).mean(0))
            yield [x + np.mean(u, 0) for x, u in zip(init, updates, strict=True)]
    return Fold(manifest, [truth[0][i] for i in indices[0]], np.concatenate(ctrl), affine, transform, budgets)


def make_fold(key, k):
    if key.startswith("B_"):
        return population(key, k)
    if key == "E_O04":
        return pulse(k)
    if key == "E_O10":
        return donor(k)
    if key in plates.SETS:
        return plate(key, k)
    return transfer(key, k)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def records(key, k):
    for rep in (1, 2, 3):
        for method in METHODS:
            base = P/"runs"/f"run{rep}"/method/key/str(k)
            if not (base/"metrics.json").is_file():
                continue
            run, scored = read(base/"run.json"), read(base/"metrics.json")
            assert scored["archive_control_check"] == "PASS", base
            for doc in (run, scored):
                assert (doc["method"], doc["key"], doc["fold"]) == (method, key, k), base
            assert sha(base/"pred.npy") == run["pred_sha256"] == scored["pred_sha256"], base
            assert scored["metric"] == ("energy_distance" if key.startswith("B_") else "budget_auc")
            yield base, rep, run, scored


def verify(key, k, scored, values):
    native = int(key in CLIPPED)
    for name, item in values.items():
        original = "persistence" if name == "control" and key.startswith("B_") else name
        actual = item["scores"][native][0]
        np.testing.assert_allclose(actual, scored["scores"][original], rtol=1e-8, atol=1e-10,
                                   err_msg=f"{key}/{k}/{name}: native score")
        if key.startswith("E_"):
            np.testing.assert_allclose(np.asarray(item["curves"])[:, native, 0], scored["curves"][original],
                                       rtol=1e-8, atol=1e-10, err_msg=f"{key}/{k}/{name}: native budget curve")


def replay(key, k, dest, version, force):
    available = list(records(key, k))
    if not available:
        return []
    panel = make_fold(key, k)
    path = dest/"cache"/f"{key}_{k}.json"
    stamp = [version, panel.manifest]
    previous = {} if force or not path.exists() else read(path)
    if previous.get("stamp") == stamp:
        refs = previous["references"]
    else:
        previous = {}
        refs = dict(control=panel.evaluate(panel.control), affine=panel.evaluate(panel.affine))
    cache = dict(stamp=stamp, references=refs, entries=previous.get("entries", {}))
    rows = []
    computed = 0
    for base, rep, run, scored in available:
        assert run["manifest_sha256"] == panel.manifest, base
        assert list(panel.control.shape) == run["predicted_shape"], base
        ident = f'{run["method"]}_{rep}'
        signature = [sha(base/"run.json"), sha(base/"metrics.json"), run["pred_sha256"]]
        cached = cache["entries"].get(ident, {})
        if cached.get("signature") != signature:
            pred = np.load(base/"pred.npy", allow_pickle=False)
            if key == "E_O10":
                np.testing.assert_array_equal(pred[:, 0], panel.control[:, 0])
            cached = dict(signature=signature, result=panel.evaluate(pred))
            cache["entries"][ident] = cached
            computed += 1
        values = dict(model=cached["result"], **refs)
        verify(key, k, scored, values)
        for i, mode in enumerate(MODES):
            for j, metric in enumerate(METRICS):
                item = dict(key=key, task=key[0], source=key[2:], method=run["method"], transform=mode,
                            metric=metric, native=int(i == int(key in CLIPPED) and j == 0),
                            fold=k, replicate=rep, seed=run["seed"], n_queries=len(panel.targets),
                            budgets=" ".join(map(str, panel.budgets)), pred_sha256=run["pred_sha256"])
                for name, value in values.items():
                    item[name] = value["scores"][i][j]
                    item[name+"_curve"] = (json.dumps([node[i][j] for node in value["curves"]])
                                           if panel.budgets else "")
                rows.append(item)
    if computed or not previous:
        write_json(path, cache)
    print("verified", key, k, len(available), "runs,", computed, "new", flush=True)
    return rows


def summarize(rows):
    columns = ("key", "task", "source", "method", "transform", "metric", "native")
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[tuple(r[c] for c in columns)][r["replicate"]].append(r)
    results = []
    for desc, reps in sorted(groups.items()):
        item = dict(zip(columns, desc, strict=True))
        folds = set(EXPECTED[item["key"]])
        complete = {i: data for i, data in reps.items() if {r["fold"] for r in data} == folds}
        if not complete:
            continue
        item.update(n_folds=len(folds), n_seeds=len(complete), n_runs=len(complete)*len(folds),
                    budgets=next(iter(complete.values()))[0]["budgets"])
        for name in ("model", "control", "affine"):
            by_seed = {i: mean(r[name] for r in values) for i, values in complete.items()}
            item[name] = mean(by_seed.values())
            if name == "model":
                for i in (1, 2, 3):
                    item[f"seed_{i}"] = by_seed.get(i, "")
                item["seed_sd"] = stdev(by_seed.values()) if len(complete) > 1 else ""
            else:
                np.testing.assert_allclose(list(by_seed.values()), item[name], rtol=1e-10, atol=1e-12)
            item[name+"_curve"] = (json.dumps(np.mean([json.loads(r[name+"_curve"])
                for values in complete.values() for r in values], 0).tolist()) if item["budgets"] else "")
        results.append(item)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=P/"expanded"/"diagnostics")
    parser.add_argument("--force", action="store_true", help="Ignore the per-fold cache")
    parser.add_argument("--require-complete", action="store_true", help="Require both models and all 3 seeds")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    dest = args.output
    (dest/"cache").mkdir(parents=True, exist_ok=True)
    dependencies = [Path(__file__)] + [Path(m.__file__) for m in
                                        (pilot, combo, donors, guide, imaging, plates, pooled)]
    signature = dict(files={f.name: sha(f) for f in dependencies}, numpy=np.__version__,
                     scipy=scipy.__version__, directions=DIRECTIONS, projection_seed_base=RNG_SEED)
    version = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    rows = []
    for key, folds in EXPECTED.items():
        for k in folds:
            rows.extend(replay(key, k, dest, version, args.force))
    summary = summarize(rows)
    total = sum(len(folds) for folds in EXPECTED.values()) * len(METHODS) * 3
    n = sum(r["native"] for r in rows)
    assert len(rows) == n * len(METRICS) * len(MODES)
    if args.require_complete and n != total:
        raise RuntimeError(f"Found {n}/{total} runs")
    write_table(dest/"folds.csv", rows)
    write_table(dest/"summary.csv", summary)
    write_json(dest/"audit.json", dict(**signature, verified_runs=n, expected_runs=total,
               summary_rows=len(summary), native_clipped=sorted(CLIPPED),
               rule="Clip only after the native support correction. Summaries include complete folds only.",
               complete=(n == total)))
    print("Verified", n, "/", total, "runs.", len(summary), "summary rows.", dest, flush=True)


if __name__ == "__main__":
    main()
