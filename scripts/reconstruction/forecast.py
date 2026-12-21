"""Fit matched direct multistep linear controls on the frozen A1 and A4 splits."""
import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np

from biowm import bergen, bergen_benchmark as bb, s02_benchmark as s02, s02_models
from biowm.prefix_models import load_frozen
from biowm.registry import Registry
from .common import BASE, archive, write

RUN = BASE / "runs"
DATA = BASE / "data/manifests"
FOLDERS = dict(S01="prefix", S04="optofgfr", S05="prefix", S06="figure3",
               S07="measured-prefix", S08="nuclear-prefix", S09="b01-b03-h100",
               M01="sfp1", M02="moma", M05="figure1e", M07="b01-h100")
SOURCES = [*FOLDERS, "S02", "M03"]
A4 = set(SOURCES) - {"M03", "S08", "S09"}


def arrays(g):
    # Keep track IDs so sliding windows do not implicitly weight long tracks more.
    parts, ids = [], []
    for i in g.starts:
        take = np.flatnonzero(g.eligible(i))
        a = g.values[take, i:i+12]
        ok = np.isfinite(a[:, 8:]).any(axis=(1, 2))
        parts.append(a[ok])
        ids.append(take[ok])
    return np.concatenate(parts), np.concatenate(ids)


def prefix(source):
    path = RUN / source / ("a1-" + FOLDERS[source] + "-v1")
    _, groups, splits, _ = load_frozen(Registry.load(), path, DATA / (source + ".json"))
    packed = {str(g.id): (*arrays(g), g.replicate if source == "S05" else str(g.id)) for g in groups}
    for fold, split in enumerate(splits.values(), 1):
        stats = json.loads((path / f"fold-{fold}.metrics.json").read_text())
        mu, sd = (np.asarray(stats[k]) for k in ("train_center", "train_scale"))
        yield fold, [(split[k], bucket, a, ids, None) for k, (a, ids, bucket) in packed.items()], mu, sd, None


def scheduled():
    config, fields = s02_models.load_frozen(RUN / "S02/a1-binary-v1", DATA / "S02.json", 4)
    data = {}
    for f in fields:
        a = np.vstack([f.ratios[:, i:i+30] for i in f.starts])[:, :, None]
        action = np.repeat([f.pulses[i:i+30] for i in f.starts], len(f.cells), axis=0)
        data[f.file_id] = (a, np.tile(np.arange(len(f.cells)), len(f.starts)), action)
    for key, split in config["splits"].items():
        mu, sd = s02.fit_scale([f for f in fields if split[f.file_id] == "train"])
        yield int(key), [(split[k], k, *v) for k, v in data.items()], mu, sd, None


def salt():
    adapter = bergen.BergenAdapter()
    for fold in (1, 2, 3):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.json"
            frozen = json.loads((RUN / f"M03/a1-v1/fold-{fold}.json").read_text())
            frozen["acquisition_manifest"] = str(DATA / "M03.json")
            path.write_text(json.dumps(frozen))
            sets = [list(adapter.examples(path, "A1", bergen.VARIANT, part)) for part in ("train", "test")]
            mu, sd = bb.standardize(sets[0])
            data = []
            for part, examples in zip(("train", "test"), sets):
                window, y = bb.pack(examples, mu, sd)
                z = np.concatenate([window.observations.numpy(), y.numpy()], axis=1)
                data.append((part, "M03", z, np.arange(len(z)), window.actions.numpy()[:, :, 0]))
            yield fold, data, 0., 1., sets[-1]


def blocks(rows, part, mu, sd, size=65000):
    for role, bucket, a, ids, action in rows:
        if part != role:
            continue
        for j in range(0, len(ids), size):
            s = slice(j, j + size)
            z = ((a[s] - mu) / sd).astype(np.float32)
            yield z, ids[s], None if action is None else action[s]


def design(history, actions):
    obs = np.isfinite(history)
    signal = np.where(obs, history, 0.)
    last_ix = np.where(obs, np.arange(history.shape[1])[None, :, None], -1).max(1, keepdims=True)
    last = np.take_along_axis(signal, last_ix.clip(0), axis=1)[:, 0, :]
    one = np.ones((len(obs), 1))
    simple = one if actions is None else np.column_stack((one, actions))
    return {"ridge": np.column_stack((simple, signal.reshape(len(obs), -1), obs.reshape(len(obs), -1))),
            "latest": np.column_stack((simple, last, last_ix[:, 0, :] >= 0)), "plan": simple}, last


def moments(x, y):
    ok = np.isfinite(y)
    gram = x.T @ x
    grams = np.stack([gram if m.all() else gram - x[~m].T @ x[~m] for m in ok.T])
    return grams, x.T @ np.where(ok, y, 0.)


def fit(rows, mu, sd, h, reveal):
    stats = {}
    for z, _, act in blocks(rows, "train", mu, sd):
        hist, y = z[:, :h], z[:, h:].reshape(len(z), -1)
        x, _ = design(hist, act)
        if act is None:
            del x["plan"]
        if reveal:
            masked = hist.copy()
            masked[:, -reveal:] = np.nan
            x["hidden"] = design(masked, act)[0]["ridge"]
        for k, xx in x.items():
            a, b = moments(xx, y)
            if k not in stats:
                stats[k] = (a, b)
            else:
                stats[k][0][:] += a
                stats[k][1][:] += b
    if reveal:
        stats["mixed"] = tuple((x+y)/2 for x, y in zip(stats["ridge"], stats.pop("hidden")))
    beta = {}
    for name, (a, b) in stats.items():
        penalty = np.eye(a.shape[-1]) * bb.RIDGE
        penalty[0, 0] = 0
        beta[name] = np.stack([np.linalg.solve(mat + penalty, col) for mat, col in zip(a, b.T)], axis=1)
    return beta


def predictions(z, act, h, reveal, beta):
    hist, truth = z[:, :h], z[:, h:]
    x, last = design(hist, act)
    for name, b in beta.items():
        pred = x["ridge" if name == "mixed" else name] @ b
        yield name, pred.reshape(truth.shape)
    yield "persistence", np.broadcast_to(last[:, None], truth.shape)
    if reveal:
        masked = hist.copy()
        masked[:, -reveal:] = np.nan
        x, last = design(masked, act)
        yield "before_persistence", np.broadcast_to(last[:, None], truth.shape)
        for name in ("ridge", "mixed"):
            yield "before_" + name, (x["ridge"] @ beta[name]).reshape(truth.shape)


def score(rows, mu, sd, h, reveal, beta, examples):
    buckets = {}
    for row in rows:
        if row[0] != "test":
            continue
        sums = {}
        counts = np.zeros(int(row[3].max()) + 1)
        for z, ids, action in blocks([row], "test", mu, sd):
            y = z[:, h:]
            n = np.isfinite(y).sum(axis=(1, 2))
            counts += np.bincount(ids[n > 0], minlength=len(counts))
            for name, pred in predictions(z, action, h, reveal, beta):
                if not np.isfinite(pred).all():
                    raise ValueError("Invalid forecast")
                err = np.nansum(abs(pred - y), axis=(1, 2)) / n.clip(1)
                if examples is None:
                    sums.setdefault(name, np.zeros_like(counts))
                    sums[name] += np.bincount(ids, weights=err, minlength=len(counts))
                else:
                    sums.setdefault(name, []).append(err)
        if examples is not None:
            # Same M03 window -> cell -> colony -> experiment aggregation.
            keys = [req.example_id.rsplit("/", 1)[0] for req, _ in examples]
            for name, parts in sums.items():
                e = np.concatenate(parts)
                cell = {}
                for k, v, valid in zip(keys, e, counts, strict=True):
                    if valid:
                        cell.setdefault(k, []).append(v)
                for _ in range(2):
                    parent = {}
                    for k, scores in cell.items():
                        parent.setdefault(k.rsplit("/", 1)[0], []).append(mean(scores))
                    cell = parent
                sums[name] = mean(mean(s) for s in cell.values())
            return sums
        valid = counts > 0
        means = {k: (v[valid]/counts[valid]).mean() for k, v in sums.items()}
        buckets.setdefault(row[1], []).append(means)
    return {name: mean(mean(d[name] for d in group) for group in buckets.values()) for name in means}


def run(source):
    loader = salt() if source == "M03" else scheduled() if source == "S02" else prefix(source)
    h = 15 if source == "S02" else 8
    reveal = (5 if source == "S02" else 1) if source in A4 else 0
    ref = {(r["unit"],r["series"]): float(r["reference"]) for r in archive()
           if r["code"] == "B01" and r["source"] == source and r["task_id"] in ("A1","A4")}
    out = []
    for fold, rows, mu, sd, examples in loader:
        beta = fit(rows, mu, sd, h, reveal)
        scores = score(rows, mu, sd, h, reveal, beta, examples)
        print(source, fold, scores, flush=True)
        for label, key in [("主结果", "persistence"), ("看到新读数前", "before_persistence"),
                           ("看到新读数后", "persistence")]:
            if key in scores and (label == "主结果" or reveal):
                np.testing.assert_allclose(scores[key], ref[str(fold), label], rtol=1e-5, atol=1e-8)
        out.append(dict(source=source, fold=fold, **scores))
    write(f"forecast_{source}.csv", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=SOURCES)
    run(parser.parse_args().source)
