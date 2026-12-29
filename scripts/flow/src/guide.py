"""O03 held-out replicate and time pilot, using the archived group order."""
import argparse
import csv
import gc
import importlib
import json
from pathlib import Path
import time

import numpy as np
from pilot import HOME, REF, RUN, SEED, digest, save

DATA = RUN / "O03/a2-untargeted-v1"
N = 128


def data(k):
    path = DATA / "run-spec.json"
    spec = json.loads(path.read_text())
    assert (spec["source"], spec["task"], spec["variant"]) == (
        "O03", "A2", "known_guide_held_out_replicate_and_time")
    assert [spec[x] for x in ("origin_hour", "fit_target_hour", "query_target_hour")] == [6, 12, 18]
    groups = spec["groups"]
    assert len(groups) == len(set(groups)) == 25
    fold = spec["folds"][str(k)]
    assert (fold["fit_replicate"], fold["query_replicate"]) == (k, 3-k)
    assert len(set(fold["selected_gene_ids"])) == 128
    sizes = fold["cells_by_role_and_guide_target"]

    def load(role):
        f = DATA / f"fold-{k}.{role}.npz"
        assert digest(f) == fold["matrix_sha256"][f.name]
        with np.load(f, allow_pickle=False) as z:
            arr = dict(z)
        assert set(arr) == set(sizes[role]) == set(groups)
        for g, x in arr.items():
            assert x.shape == (sizes[role][g], 128) and len(x) > 0
            assert np.isfinite(x).all() and (x >= 0).all()
        return arr

    return groups, sizes["truth"], load, digest(path)


def sample(k, groups, counts, origin):
    # The archive interleaves its origin and target draws. Only the number of
    # target rows is needed to advance the RNG before sampling the next origin.
    rng = np.random.default_rng(SEED + k)
    xs, target_indices = [], []
    for g in groups:
        x = origin[g]
        xs.append(x[rng.choice(len(x), N, replace=len(x) < N)])
        m = counts[g]
        target_indices.append(rng.choice(m, min(m, N), replace=False))
    return np.stack(xs), target_indices


def predict(a, k, out):
    start = time.monotonic()
    groups, counts, load, sha = data(k)
    fit0, fit1 = load("fit_origin"), load("fit_target")
    n = len(groups)
    cov = np.column_stack((np.zeros(n), np.ones(n), np.eye(n))).astype(np.float32)
    pairs = [(fit0[g], fit1[g], c) for g, c in zip(groups, cov, strict=True)]
    seed = SEED + k
    print("fit", a.method, a.key, k, n, "groups", flush=True)
    adapter = importlib.import_module(a.method + "_adapter")
    f = adapter.fit(pairs, a.steps, a.batch, seed, a.width, out)
    fit_end = time.monotonic()
    x, _ = sample(k, groups, counts, load("query_origin"))
    query_cov = cov.copy()
    query_cov[:, 1] = 2.0
    y = np.stack([f(src, c) for src, c in zip(x, query_cov, strict=True)])
    assert y.shape == x.shape and np.isfinite(y).all()
    np.save(out / "pred.npy", y, allow_pickle=False)
    stats = dict(method=a.method, fold=k, key=a.key, seed=seed, batch=a.batch,
                 width=a.width, steps=a.steps, groups=n, group_order=groups,
                 predicted_shape=list(y.shape), negative_fraction=float((y < 0).mean()),
                 training_seconds=fit_end-start, predict_seconds=time.monotonic()-fit_end,
                 wall_seconds=time.monotonic()-start, pred_sha256=digest(out/"pred.npy"),
                 manifest_sha256=sha, adapter_sha256=digest(Path(adapter.__file__)),
                 runner_sha256=digest(Path(__file__)), fit_time=[0, 1], query_time=[0, 2])
    if a.method == "devo":
        stats["backend"] = f.stats
    else:
        import jax
        stats["backend"] = json.loads((out/"cellflow_train.json").read_text())
        stats["backend"]["peak_gpu_mib"] = jax.devices("gpu")[0].memory_stats()["peak_bytes_in_use"]/2**20
    save(out/"run.json", stats)
    print("predicted", a.key, k, round(stats["wall_seconds"], 1), "s", flush=True)


def score(a, k, out):
    from biowm.o10_benchmark import energy
    groups, counts, load, sha = data(k)
    run = json.loads((out/"run.json").read_text())
    assert run["manifest_sha256"] == sha and run["pred_sha256"] == digest(out/"pred.npy")
    assert (run["method"], run["key"], run["fold"], run["group_order"]) == (a.method, a.key, k, groups)
    y = np.load(out/"pred.npy", allow_pickle=False)
    x, indices = sample(k, groups, counts, load("query_origin"))
    assert y.shape == x.shape and np.isfinite(y).all()
    fit0, fit1, truth = load("fit_origin"), load("fit_target"), load("truth")
    # Match populations.measured_pairs: a common training velocity, not a
    # separately fitted shift for every guide. Durations are 6 h and 12 h.
    rate = np.mean([(fit1[g].mean(0)-fit0[g].mean(0))/6 for g in groups], axis=0)
    targets = [truth[g][idx] for g, idx in zip(groups, indices, strict=True)]
    candidates = {"model": y, "persistence": x, "affine": x + rate*12}
    by_group = {name: [energy(b, p) for b, p in zip(targets, pred, strict=True)]
                for name, pred in candidates.items()}
    scores = {name: float(np.mean(values)) for name, values in by_group.items()}
    with (REF/"population_O03.csv").open() as fp:
        ref = [r for r in csv.DictReader(fp) if int(r["unit"]) == k and int(r["draws"]) == 1]
    assert ref
    for name in ("persistence", "affine"):
        for row in ref:
            np.testing.assert_allclose(scores[name], float(row[name]), rtol=2e-6, atol=1e-8)
    save(out/"metrics.json", dict(method=a.method, key=a.key, fold=k, metric="energy_distance",
         scores=scores, group_order=groups, by_group=by_group, archive_control_check="PASS",
         pred_sha256=run["pred_sha256"]))
    print("scored", a.key, k, scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["predict", "score"])
    p.add_argument("method", choices=["devo", "cellflow"])
    p.add_argument("tag")
    p.add_argument("key", choices=["B_O03"])
    p.add_argument("--fold", type=int, choices=[1, 2])
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--width", type=int, default=256)
    args = p.parse_args()
    assert args.tag.replace("_", "").isalnum()
    for k in ([args.fold] if args.fold else [1, 2]):
        out = HOME/"runs"/args.tag/args.method/args.key/str(k)
        if args.action == "predict":
            if (out/"run.json").exists():
                prev = json.loads((out/"run.json").read_text())
                assert all(prev[n] == getattr(args, n) for n in ("method", "steps", "batch", "width"))
                assert digest(out/"pred.npy") == prev["pred_sha256"]
                assert digest(DATA/"run-spec.json") == prev["manifest_sha256"]
                continue
            out.mkdir(parents=True, exist_ok=True)
            predict(args, k, out)
            gc.collect()
        else:
            score(args, k, out)
