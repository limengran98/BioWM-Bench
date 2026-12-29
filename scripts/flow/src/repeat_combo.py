"""O08 held-out known-drug combinations. Only the scoring command opens outcomes."""
import argparse
import csv
import gc
import importlib
import json
from pathlib import Path
import time

import numpy as np

from pilot import HOME, REF, RUN, SEED, digest, save

DATA = RUN / "O08/b-combinations-v1"
ROLES = ("query", "support-1", "support-2")
KEY = "E_O08"


def data(k):
    manifest = DATA / f"dataset-fold-{k}.json"
    pointer = json.loads(manifest.read_text())
    path = DATA / "run-spec.json"
    assert digest(path) == pointer["input_spec_sha256"]
    spec = json.loads(path.read_text())
    assert (spec["source"], spec["task"], spec["variant"]) == (
        "O08", "B", "combo_endpoint_heldout_combination")
    assert spec.get("budgets", [0, 1, 2]) == [0, 1, 2]
    detail = spec["folds"][str(k)]

    def load(role):
        f = DATA / f"fold-{k}.{role}.npz"
        assert digest(f) == pointer["matrix_sha256"][f.name], f
        with np.load(f, allow_pickle=False) as z:
            return dict(z)

    fit = load("fit")
    x, labels = fit["expression"], fit["conditions"]
    assert x.shape == (len(labels), 256) and np.isfinite(x).all()
    assert "DMSO" in labels and not set(labels) & set(detail["all_heldout_combinations"])
    vocab = sorted(set("+".join(labels).split("+")) - {"DMSO"})
    panels = [load(role + "-inputs") for role in ROLES]
    arms = set(panels[0]["conditions"])
    assert arms and not arms & set(labels)
    assert all(len(s.split("+")) == 2 and set(s.split("+")) <= set(vocab) for s in arms)
    seen = set()
    for panel in panels:
        c, w, src = panel["conditions"], panel["wells"], panel["controls"]
        assert set(c) == arms and len(w) == len(c)
        assert src.shape == (len(c), x.shape[1]) and np.isfinite(src).all()
        wells = set(zip(c, w, strict=True))
        assert not wells & seen, "O08 support and query wells overlap"
        seen.update(wells)
    return fit, vocab, panels, load, digest(manifest)


def encode(labels, vocab):
    return np.asarray([[float(drug in label.split("+")) for drug in vocab]
                       for label in labels], dtype=float)


def predict(a, k, out):
    start = time.monotonic()
    fit, vocab, panels, _, sha = data(k)
    x, labels = fit["expression"], fit["conditions"]
    vehicle = x[labels == "DMSO"]

    def cov(label):
        # The first two positions identify control and treatment at one endpoint.
        return np.r_[0, 1, encode([label], vocab)[0]].astype(np.float32)

    groups = [(vehicle, x[labels == label], cov(label))
              for label in sorted(set(labels) - {"DMSO"})]
    seed = SEED + k + a.seed_offset
    adapter = importlib.import_module(a.method + "_adapter")
    print("fit", a.method, KEY, k, len(groups), "conditions", flush=True)
    f = adapter.fit(groups, a.steps, a.batch, seed, a.width, out)
    fit_end = time.monotonic()
    controls = np.concatenate([p["controls"] for p in panels])
    tags = np.concatenate([p["conditions"] for p in panels])
    y = np.empty_like(controls, dtype=np.float32)
    for label in sorted(set(tags)):
        mask = tags == label
        values = f(controls[mask], cov(label))
        assert values.shape == (mask.sum(), y.shape[1])
        y[mask] = values
    assert np.isfinite(y).all()
    np.save(out / "pred.npy", y, allow_pickle=False)
    stats = dict(method=a.method, fold=k, key=KEY, seed=seed, batch=a.batch, width=a.width,
                 steps=a.steps, groups=len(groups), predicted_shape=list(y.shape),
                 vocabulary=vocab, role_rows={r: len(p["controls"]) for r, p in zip(ROLES, panels)},
                 negative_fraction=float((y < 0).mean()), training_seconds=fit_end - start,
                 predict_seconds=time.monotonic() - fit_end, wall_seconds=time.monotonic() - start,
                 pred_sha256=digest(out / "pred.npy"), manifest_sha256=sha,
                 adapter_sha256=digest(Path(adapter.__file__)), runner_sha256=digest(Path(__file__)))
    if a.method == "devo":
        stats["backend"] = f.stats
    else:
        import jax
        stats["backend"] = json.loads((out / "cellflow_train.json").read_text())
        stats["backend"]["peak_gpu_mib"] = jax.devices("gpu")[0].memory_stats()["peak_bytes_in_use"] / 2**20
    save(out / "run.json", stats)
    print("predicted", KEY, k, round(stats["wall_seconds"], 1), "s", flush=True)


def score(a, k, out):
    from biowm.o08_cpa import evaluate

    fit, vocab, panels, load, sha = data(k)
    stat = json.loads((out / "run.json").read_text())
    assert (stat["method"], stat["key"], stat["fold"]) == (a.method, KEY, k)
    assert digest(out / "pred.npy") == stat["pred_sha256"] and sha == stat["manifest_sha256"]
    y = np.load(out / "pred.npy", allow_pickle=False)
    assert stat["vocabulary"] == vocab and np.isfinite(y).all()
    sizes = [len(panel["controls"]) for panel in panels]
    assert y.shape == (sum(sizes), 256)
    for role, n in zip(ROLES, sizes):
        truth = load(role + "-truth")["expression"]
        assert truth.shape == (n, 256) and np.isfinite(truth).all()
    # Same cell-weighted additive ridge shift as transfer.pooled("combo").
    train = fit["expression"].astype(float)
    design = encode(fit["conditions"], vocab)
    delta = train - train[fit["conditions"] == "DMSO"].mean(0)
    coef = np.linalg.solve(design.T @ design + 1e-3 * np.eye(len(vocab)), design.T @ delta)
    ctrl = [p["controls"].astype(float) for p in panels]
    affine = [x + encode(p["conditions"], vocab) @ coef for x, p in zip(ctrl, panels)]
    candidates = dict(model=np.split(y, np.cumsum(sizes)[:-1]), control=ctrl, affine=affine)
    curves, scores, queries = {}, {}, {}
    for name, arrays in candidates.items():
        ordered = iter(zip(panels, arrays, strict=True))

        def frozen(observed):
            expected, predictions = next(ordered)
            for key in ("conditions", "wells", "controls"):
                np.testing.assert_array_equal(observed[key], expected[key])
            return predictions

        # B11 is the scorer's fixed key for the caller-supplied predictions.
        row = evaluate(DATA, k, frozen, fit["training_mean"])["B11"]
        assert next(ordered, None) is None
        scores[name] = float(row["budget_auc"])
        curves[name] = [p["energy_distance"] for p in row["budgets"]]
        queries[name] = [p["energy_distance_by_arm"] for p in row["budgets"]]
    with (REF / "transfer_O08.csv").open() as fp:
        ref = {r["control"]: r for r in csv.DictReader(fp) if int(r["fold"]) == k}
    for name in ("control", "affine"):
        assert ref[name]["budgets"].split() == ["0", "1", "2"]
        np.testing.assert_allclose(scores[name], float(ref[name]["auc"]), rtol=2e-6, atol=1e-8)
        np.testing.assert_allclose(curves[name], np.fromstring(ref[name]["energies"], sep=" "), rtol=2e-6)
    save(out / "metrics.json", dict(method=a.method, key=KEY, fold=k, metric="budget_auc",
                                    scores=scores, curves=curves, queries=queries,
                                    archive_control_check="PASS", pred_sha256=stat["pred_sha256"]))
    print("scored", KEY, k, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["predict", "score"])
    parser.add_argument("method", choices=["devo", "cellflow"])
    parser.add_argument("tag")
    parser.add_argument("key", choices=[KEY])
    parser.add_argument("--fold", type=int, choices=[1, 2, 3])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--seed-offset",type=int,required=True)
    a = parser.parse_args()
    assert a.tag.replace("_", "").isalnum()
    for k in ([a.fold] if a.fold else [1, 2, 3]):
        out = HOME / "runs" / a.tag / a.method / KEY / str(k)
        if a.action == "predict":
            if (out / "run.json").exists():
                prev = json.loads((out / "run.json").read_text())
                assert prev["seed"] == SEED+k+a.seed_offset
                assert all(prev[n] == getattr(a, n) for n in ("method", "steps", "batch", "width"))
                assert digest(out / "pred.npy") == prev["pred_sha256"]
                continue
            out.mkdir(parents=True, exist_ok=True)
            predict(a, k, out)
            gc.collect()
        else:
            score(a, k, out)
