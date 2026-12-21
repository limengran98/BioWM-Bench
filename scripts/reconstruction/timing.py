"""CPU replay with archived weights, original batching, and training-only linear policies."""
import argparse
import multiprocessing as mp
from statistics import mean
import json

import numpy as np
import torch

from .common import BASE, read, write
from scripts.icml_followup import s02, s02_models, peak_event, minute_votes, Registry, predict, DEVICE
from scripts.ablate_a1_history import visible

ROOT = BASE / "runs/S02"
FIT = BASE / "pilot-runs/forecast-information-v1"
ARMS = ["last_frame", "history", "last_frame_and_schedule"]
METHODS = ["B07", "B08", "B06", "B05", "B02", "B03", "B04", "B01"] + ARMS


def load_model(code, fold, mu, sd):
    model_id = "B03" if code in ARMS else code
    model = registry.initialize_trajectory(model_id, observations=1, actions=1, outputs=1)
    if code in ARMS:
        path = FIT / ("followup/A1/primary" if code == ARMS[-1] else "A1/S02/primary")
        assert json.loads((path / "run-spec.json").read_text())["frozen_protocol_sha256"] == spec_sha
        state = torch.load(path / f"B03.fold-{fold}.pt", map_location="cpu", weights_only=True)[code]
    else:
        path = ROOT / ("a1-binary-v1" if code == "B01" else f"a1-binary-{code}-h100-v1")
        if code != "B01":
            assert json.loads((path / "run-spec.json").read_text())["baseline_protocol_sha256"] == spec_sha
        ck = torch.load(path / f"{code}.fold-{fold}.pt", map_location="cpu", weights_only=True)
        np.testing.assert_allclose([mu, sd], [ck["feature_center"], ck["feature_scale"]], rtol=1e-8)
        state = ck["state_dict"]
    model.load_state_dict(state)
    return model.eval()


def features(f, mu, sd):
    plans, history = [], []
    for i in f.starts:
        plans.append(f.pulses[i:i+30])
        a = f.ratios[:, i:i+15].astype(float)
        z = (a[np.isfinite(a[:, -1])] - mu) / sd
        history.append(np.nansum(z, axis=0) / np.maximum(1, np.isfinite(z).sum(0)))
    return np.column_stack([np.ones(len(plans)), plans, history])


def field_data(f, mu, sd):
    window, truth = s02.field_windows(f, mu, sd)
    origin = window.observed[:, -1, 0].numpy().reshape(truth.shape[:2])
    return window, truth, origin


def labels(y, origin):
    peaks, clear = peak_event(y)
    return minute_votes(peaks, clear & origin), (clear & origin).sum(axis=1)


def train(fs, mu, sd):
    xx, yy, patterns = [], [], set()
    for f in fs:
        x = features(f, mu, sd)
        patterns.update(map(tuple, x[:, 1:31]))
        votes, n = labels(*field_data(f, mu, sd)[1:])
        use = n > 0
        w = np.sqrt(n[use, None] / n.sum())
        xx.append(x[use] * w)
        yy.append(votes[use] / n[use, None] * w)
    x, y = np.vstack(xx), np.vstack(yy)
    widths = {"fixed": 1, "schedule": 31, "schedule_history": 46}
    beta = {k: np.linalg.lstsq(x[:, :p], y, rcond=None)[0] for k, p in widths.items()}
    return beta, patterns, {f.program for f in fs}


def direct(x, b):
    scores = x[:, :len(b)] @ b
    return (scores >= scores.max(axis=1, keepdims=True) - 1e-10).argmax(axis=1)


@torch.inference_mode()
def run_field(job):
    idx, method = job
    f = fields[idx]
    fold = f.replicate
    mu, sd, beta, patterns, programs = frozen[fold]
    window, y, origin = field_data(f, mu, sd)
    x = features(f, mu, sd)
    error = ""
    if method == "controls":
        decisions = {name: direct(x, b) for name, b in beta.items()}
        # Permute the timing plans within field as a negative control, independently of the truths.
        order = np.random.default_rng(4167 + idx).permutation(len(x))
        decisions["shuffled"] = decisions["schedule"][order]
    else:
        model = load_model(method, fold, mu, sd)
        seed = 20261215 + idx
        torch.manual_seed(seed)
        np.random.seed(seed)
        inp = visible(window, method) if method in ARMS else window
        pred = predict(model, inp, DEVICE)["point"].numpy().reshape(y.shape)
        assert np.isfinite(pred).all()
        decisions = {method: minute_votes(pred.argmax(-1), origin).argmax(-1)}
        error = s02.summarize_errors(pred - y)["nmae"]
    votes, n = labels(y, origin)
    novel = np.array([tuple(z) not in patterns for z in x[:, 1:31]])
    rows = []
    for name, pick in decisions.items():
        hits = votes[np.arange(len(pick)), pick]
        rows.append(dict(fold=fold, field=f.file_id, policy=name, nmae=error, choices=len(pick),
                         origins=int(origin.sum()), peaks=int(n.sum()), hits=int(hits.sum()),
                         novel_windows=int(novel.sum()), novel_peaks=int(n[novel].sum()),
                         novel_hits=int(hits[novel].sum()), novel_program=int(f.program not in programs)))
    return rows


def run(workers):
    global registry, spec_sha, fields, frozen
    torch.set_num_threads(1)
    registry = Registry.load()
    spec_sha = s02.digest(ROOT / "a1-binary-v1/run-spec.json")
    spec, fields = s02_models.load_frozen(ROOT / "a1-binary-v1", BASE / "data/manifests/S02.json", 4)
    frozen = {}
    for fold, membership in spec["splits"].items():
        fs = [f for f in fields if membership[f.file_id] == "train"]
        mu, sd = s02.fit_scale(fs)
        frozen[int(fold)] = (mu, sd, *train(fs, mu, sd))
    jobs = [(i, m) for m in ["controls", *METHODS] for i in range(len(fields))]
    rows = []
    with mp.get_context("fork").Pool(workers) as pool:
        for j, result in enumerate(pool.imap_unordered(run_field, jobs), 1):
            rows.extend(result)
            if j % len(fields) == 0:
                print(j, "/", len(jobs), result[0]["policy"], flush=True)
    rows.sort(key=lambda r: (r["fold"], r["field"], r["policy"]))
    old = {(r["field"], r["policy"]):r for r in read("reports/icml_followup/s02_by_field.csv")}
    for row in rows:
        name = {"B01":"ARX", "B03":"GRU", "fixed":"train_fixed"}.get(row["policy"])
        if name:
            a = old[row["field"], name]
            assert (row["peaks"], row["hits"]) == (int(a["eligible_peaks"]), int(a["hits"]))
    write("s02_fields.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    run(p.parse_args().workers)
