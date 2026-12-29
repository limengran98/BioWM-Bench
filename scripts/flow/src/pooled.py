"""Frozen BioWM task E transfer. Query and support outcomes are opened only in score."""
import argparse
import csv
import gc
import importlib
import json
import os
from pathlib import Path
from statistics import mean
import time

import numpy as np

from pilot import HOME, REF, RUN, SEED, digest, save

DATA = {
    "E_O03": ("O03/b-untargeted-v1", "unseen_guide_at_later_time", 6, [0, 1]),
    "E_O07known": ("O07/b-whole-known-target-v1", "known_genetic_target_cross_pool", 1, [0, 1, 2]),
    "E_O07novel": ("O07/b-whole-v1", "unseen_genetic_target", 3, [0, 1, 2]),
}
KNOWN = "E_O07known"


def data(key, k):
    folder, variant, _, budgets = DATA[key]
    root = RUN / folder
    manifest = root / "run-spec.json"
    spec = json.loads(manifest.read_text())
    assert (spec["source"], spec["task"], spec["variant"]) == (folder.split("/")[0], "B", variant)
    assert spec.get("budgets", [0, 1, 2]) == budgets
    detail = spec["folds"][str(k)]
    if key != "E_O03":
        pointer = root / f"dataset-fold-{k}.json"
        desc = json.loads(pointer.read_text())
        assert digest(manifest) == desc["input_spec_sha256"]
        manifest = pointer

    def load(role):
        path = root / f"fold-{k}.{role}.npz"
        expected = detail["matrices"][role] if key == "E_O03" else desc["matrix_sha256"][path.name]
        assert digest(path) == expected, path
        with np.load(path, allow_pickle=False) as z:
            return dict(z)

    fit = load("fit")
    n, d = fit["expression"].shape
    assert n and d in (128, 256) and fit["controls"].shape == (n, d) and fit["targets"].shape == (n,)
    assert all(np.isfinite(fit[name]).all() for name in ("expression", "controls", "training_mean"))
    vocab = sorted(set(fit["targets"].astype(str)))
    roles = ["query"] + [f"support-{b}" for b in budgets[1:]]
    panels = [load(r + "-inputs") for r in roles]
    arms = set(panels[0]["targets"].astype(str))
    for panel in panels:
        labels = panel["targets"].astype(str)
        assert labels.ndim == 1 and arms and arms <= set(labels)
        assert panel["controls"].shape == (len(labels), d) and np.isfinite(panel["controls"]).all()
        if key == KNOWN:
            assert set(labels) <= set(vocab)
        else:
            assert not set(labels) & set(vocab)
    return fit, vocab, roles, panels, load, digest(manifest)


def predict(a, k, out):
    start = time.monotonic()
    fit, vocab, roles, panels, _, sha = data(a.key, k)
    train_labels = fit["targets"].astype(str)
    # The first two slots distinguish control and response, not physical times.
    codes = np.column_stack((np.zeros(len(vocab)), np.ones(len(vocab)), np.eye(len(vocab)))).astype("f")
    cov = dict(zip(vocab, codes, strict=True))
    groups = []
    for label in vocab:
        use = train_labels == label
        groups.append((fit["controls"][use], fit["expression"][use], cov[label]))
    seed = SEED + k
    module = "cf_multi" if a.method == "cellflow" and os.environ.get("CF_MULTI") else a.method + "_adapter"
    adapter = importlib.import_module(module)
    print("fit", a.method, a.key, k, len(groups), "groups", flush=True)
    f = adapter.fit(groups, a.steps, a.batch, seed, a.width, out)
    fit_end = time.monotonic()
    x = np.concatenate([p["controls"] for p in panels])
    if a.key == KNOWN:
        tags = np.concatenate([p["targets"] for p in panels]).astype(str)
        indices = {t: np.flatnonzero(tags == t) for t in sorted(set(tags))}
        requests = [(x[idx], cov[t]) for t, idx in indices.items()]
        if hasattr(f, "many"):
            results = f.many(requests, pad_to_max=True)
            for i in [0,len(requests)//2,len(requests)-1]:
                np.testing.assert_allclose(results[i], f(*requests[i]),rtol=3e-4,atol=3e-5)
            print("CellFlow bulk/scalar prediction checks PASS", flush=True)
        else:
            results = (f(*r) for r in requests)
        y = np.empty_like(x, dtype=np.float32)
        for idx, result in zip(indices.values(), results, strict=True):
            assert result.shape == (len(idx), x.shape[1])
            y[idx] = result
        mode = "training target one-hot"
    else:
        # No descriptions or fitted IDs for unseen targets. Never generate a
        # separate feature, call or random seed per unseen identity.
        blank = np.zeros(codes.shape[1], np.float32)
        blank[1] = 1
        y = np.asarray(f(x, blank), dtype=np.float32)
        mode = "target-agnostic fallback"
    assert y.shape == x.shape and np.isfinite(y).all()
    np.save(out / "pred.npy", y, allow_pickle=False)
    stats = dict(method=a.method, fold=k, key=a.key, seed=seed, batch=a.batch, width=a.width,
                 steps=a.steps, groups=len(groups), predicted_shape=list(y.shape), vocabulary=vocab,
                 conditioning=mode, budgets=DATA[a.key][3], adapter_module=module,
                 role_rows={r: len(p["controls"]) for r, p in zip(roles, panels, strict=True)},
                 negative_fraction=float((y < 0).mean()), training_seconds=fit_end-start,
                 predict_seconds=time.monotonic()-fit_end, wall_seconds=time.monotonic()-start,
                 pred_sha256=digest(out/"pred.npy"), manifest_sha256=sha,
                 adapter_sha256=digest(Path(adapter.__file__)), runner_sha256=digest(Path(__file__)))
    if a.method == "devo":
        stats["backend"] = f.stats
    else:
        import jax
        stats["backend"] = json.loads((out/"cellflow_train.json").read_text())
        stats["backend"]["peak_gpu_mib"] = jax.devices("gpu")[0].memory_stats()["peak_bytes_in_use"]/2**20
    save(out/"run.json", stats)
    print("predicted", a.key, k, round(stats["wall_seconds"], 1), "s", flush=True)


def score(a, k, out):
    from biowm.metrics import budget_auc
    from biowm.o02_benchmark import population_distance

    fit, vocab, roles, panels, load, sha = data(a.key, k)
    stat = json.loads((out/"run.json").read_text())
    budgets = DATA[a.key][3]
    assert (stat["method"], stat["key"], stat["fold"]) == (a.method, a.key, k)
    assert stat["manifest_sha256"] == sha and digest(out/"pred.npy") == stat["pred_sha256"]
    assert stat["vocabulary"] == vocab and stat["budgets"] == budgets
    y = np.load(out/"pred.npy", allow_pickle=False)
    sizes = [len(p["controls"]) for p in panels]
    assert y.shape == (sum(sizes), fit["expression"].shape[1]) and np.isfinite(y).all()
    pieces = np.split(y, np.cumsum(sizes)[:-1])
    # transfer.pooled weights training cells in the global shift, support
    # groups equally within target and query targets equally within fold.
    delta = fit["expression"].astype(float) - fit["controls"]
    if a.key == KNOWN:
        shifts = {t: delta[fit["targets"] == t].mean(0) for t in set(fit["targets"])}
    else:
        shift = delta.mean(0)
    truth, estimates = [], []
    for r, panel, values in zip(roles, panels, pieces, strict=True):
        observed = load(r + "-truth")["expression"].astype(float)
        assert observed.shape == values.shape and np.isfinite(observed).all()
        truth.append(observed)
        ctrl = panel["controls"].astype(float)
        base = np.broadcast_to(fit["training_mean"], ctrl.shape).astype(float)
        change = np.stack([shifts[t] for t in panel["targets"]]) if a.key == KNOWN else shift
        estimates.append(dict(model=values.astype(float), control=ctrl, affine=ctrl+change,
                              mean=base, static_mean=base))
    labels = panels[0]["targets"]
    arms = sorted(set(labels))
    curves, scores, queries = {}, {}, {}
    for name in estimates[0]:
        residuals = {t: [] for t in arms}
        by_budget = []
        for i, b in enumerate(budgets):
            values = {}
            for t in arms:
                idx = labels == t
                pred = estimates[0][name][idx]
                if b and name != "static_mean":
                    mask = panels[i]["targets"] == t
                    residuals[t].append((truth[i][mask] - estimates[i][name][mask]).mean(0))
                    pred = pred + np.mean(residuals[t], axis=0)
                values[str(t)] = population_distance(truth[0][idx], pred)
            by_budget.append(values)
        curves[name] = [mean(v.values()) for v in by_budget]
        scores[name] = budget_auc(list(zip(budgets, curves[name], strict=True)), max_budget=budgets[-1])
        if name in ("model", "control", "affine"):
            queries[name] = by_budget

    published = {"E_O03": "control", "E_O07known": "static_mean", "E_O07novel": "mean"}[a.key]
    with (REF / f"transfer_{a.key[2:]}.csv").open() as fp:
        ref = {r["control"]: r for r in csv.DictReader(fp) if int(r["fold"]) == k}
    assert set(ref) == {"published", "control", "affine", "mean", "static_mean"}
    for label, row in ref.items():
        name = published if label == "published" else label
        assert list(map(int, row["budgets"].split())) == budgets
        expected = [float(row[j]) for j in ("auc", "start", "final")]
        np.testing.assert_allclose([scores[name], curves[name][0], curves[name][-1]], expected,
                                   rtol=2e-6, atol=1e-8)
        np.testing.assert_allclose(curves[name], np.fromstring(row["energies"], sep=" "),
                                   rtol=2e-6, atol=1e-8)
    save(out/"metrics.json", dict(method=a.method, key=a.key, fold=k, metric="budget_auc",
                                  scores=scores, curves=curves, queries=queries, budgets=budgets,
                                  conditioning=stat["conditioning"], published_reference=published,
                                  archive_control_check="PASS", pred_sha256=stat["pred_sha256"]))
    print("scored", a.key, k, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["predict", "score"])
    parser.add_argument("method", choices=["devo", "cellflow"])
    parser.add_argument("tag")
    parser.add_argument("key", choices=DATA)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=256)
    a = parser.parse_args()
    assert a.tag.replace("_", "").isalnum()
    folds = range(1, DATA[a.key][2] + 1)
    if a.fold is not None and a.fold not in folds:
        parser.error(f"Invalid {a.key} fold {a.fold}")
    for k in ([a.fold] if a.fold is not None else folds):
        out = HOME/"runs"/a.tag/a.method/a.key/str(k)
        if a.action == "predict":
            if (out/"run.json").exists():
                prev = json.loads((out/"run.json").read_text())
                assert all(prev[n] == getattr(a, n) for n in ("method", "steps", "batch", "width", "key"))
                assert digest(out/"pred.npy") == prev["pred_sha256"]
                continue
            out.mkdir(parents=True, exist_ok=True)
            predict(a, k, out)
            gc.collect()
        else:
            score(a, k, out)
