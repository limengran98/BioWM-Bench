"""Retrospective single-step acquisition on archived trajectory folds, H100 only."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from biowm.prefix_forecast import forecast_window
from biowm.prefix_models import load_frozen
from biowm.registry import Registry

SOURCES = {"S05": "prefix", "S06": "figure3", "S07": "measured-prefix"}
MODELS = ("B03", "B04", "B05")
RULES = ("disagreement", "recent", *MODELS)
ROOT = Path("reports/decision_pilot")
SPEC = "ade418ed045715a978237d370fa7c9fc070059aafe85c020dc21bb9a3c50a85f"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def blocks(source, groups):
    """Group simultaneous records, without selecting tracks on future availability."""
    data = defaultdict(dict)
    for g in groups:
        if source == "S05":
            data[g.acquisition, g.replicate][str(g.id)] = g.values
            continue
        where = defaultdict(list)
        for i, key in enumerate(g.cell_ids):
            if source == "S06":
                slide, field, _ = key.split("/")
            else:
                slide, field = "fields", key.split("/", 1)[0]
            where[slide, field].append(i)
        for (slide, field), ix in where.items():
            data[g.id, slide][field] = g.values[ix]
    return data


def candidates(fields, start):
    # Only frames 1 through 7 may influence eligibility, even when tracks end.
    result = []
    for key, array in sorted(fields.items()):
        recent = array[:, start + 5:start + 7]
        ids = np.flatnonzero(np.isfinite(recent).all(axis=(1, 2)))
        if len(ids) >= 5:
            result.append((key, ids))
    return result


def episodes(source, fold, groups):
    meta, arrays, lengths = [], [], []
    skipped = 0
    for (acq, block), fields in sorted(blocks(source, groups).items()):
        frames, = {v.shape[1] for v in fields.values()}
        for start in range(0, frames - 11, 4):
            accepted = candidates(fields, start)
            if len(accepted) < 2:
                skipped += 1
                continue
            lengths.append(len(accepted))
            for key, ids in accepted:
                meta.append(dict(source=source, fold=fold, acquisition=acq, batch=block,
                                 origin=start + 7, unit=key, cells=len(ids)))
                arrays.append(fields[key][ids, start:start + 12])
    return meta, np.concatenate(arrays), lengths, skipped


def models_for(registry, path, spec, fold, source, lane, device):
    models, checksums = [], {}
    metrics = json.loads((path / f"fold-{fold}.metrics.json").read_text())
    mu, sd = (metrics[k] for k in ("train_center", "train_scale"))
    width = len(mu)
    for code in MODELS:
        version = 2 if (source, code) == ("S06", "B04") else 1
        folder = path.parent / f"a1-{SOURCES[source]}-{code}-h100-v{version}"
        if lane == "replay":
            folder = folder.with_name(folder.name + "-replay")
        record = json.loads((folder / "run-spec.json").read_text())
        if (record["baseline_protocol_sha256"] != digest(path / "run-spec.json")
                or record["splits"] != spec["splits"] or record["methods"] != [code]):
            raise ValueError(f"frozen split mismatch {folder}")
        weight = folder / f"{code}.fold-{fold}.pt"
        checksums[code] = digest(weight)
        ck = torch.load(weight, map_location=device, weights_only=True)
        if (ck["fold"], ck["method"], ck["feature_center"], ck["feature_scale"]) != (fold, code, mu, sd):
            raise ValueError(f"checkpoint mismatch {weight}")
        model = registry.initialize_trajectory(code, observations=width, actions=0, outputs=width)
        model.to(device).load_state_dict(ck["state_dict"])
        models.append(model.eval())
    return models, checksums, [torch.tensor(v, device=device, dtype=torch.float64) for v in (mu, sd)]


def predict(models, history, frame):
    out = []
    for batch in history.split(2048):
        window = forecast_window(batch, frame)
        out.append(torch.stack([model(window)["point"] for model in models], dim=1))
    points = torch.cat(out)
    if not torch.isfinite(points).all():
        raise ValueError("non-finite prediction")
    return points


def segment(x, sizes, reduction="mean"):
    return torch.segment_reduce(x.double().contiguous(), reduction, lengths=sizes)


def decide(models, past, frame, sizes, lengths):
    """Commit every priority rank before requesting the reveal or outcome."""
    if past.shape[1] != 7:
        raise ValueError("the decision can only see the first seven frames")
    hidden = torch.cat([past, torch.full_like(past[:, :1], float("nan"))], 1)
    prior = predict(models, hidden, frame)
    spread = (prior - prior.roll(1, dims=1)).abs().mean((1, 2, 3))
    recent = (past[:, -1] - past[:, -2]).abs().mean(1)
    own = (prior - past[:, None, -1:, :]).abs().mean((2, 3))
    scores = segment(torch.column_stack((spread, recent, own)), sizes)
    if not torch.isfinite(scores).all():
        raise ValueError("invalid priorities")
    # Stable sorting keeps the pre-specified ID order on exact ties.
    ranks = torch.cat([s.argsort(dim=0, descending=True, stable=True).argsort(dim=0) + 1
                       for s in scores.split(lengths)])
    return prior, scores, ranks


def evaluate(models, prior, observed, future, frame, sizes):
    posterior = predict(models, observed, frame)
    available = torch.isfinite(future)
    valid = available.any((1, 2))
    n = segment(valid, sizes, "sum")
    read = segment(observed[:, 7].isfinite().any(1), sizes, "sum")
    metrics = []
    for prediction in (prior, posterior):
        loss = (prediction - future[:, None]).abs().nanmean((2, 3))
        total = segment(torch.where(valid[:, None], loss, 0), sizes, "sum")
        metrics.append(total / n[:, None].clamp_min(1))
    return n, read, *metrics


@torch.inference_mode()
def run(args):
    if digest(ROOT / "protocol.md") != SPEC:
        raise RuntimeError("protocol changed")
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("H100 required, no CPU fallback")
    device = torch.device("cuda:0")
    torch.manual_seed(20261221)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    registry = Registry.load()
    folder = ROOT / args.lane
    folder.mkdir(exist_ok=True)
    for source in args.sources:
        started = perf_counter()
        print(source, args.lane, "reading frozen acquisition data", flush=True)
        path = args.payload / "runs" / source / ("a1-" + SOURCES[source] + "-v1")
        spec, groups, splits, frame = load_frozen(registry, path, args.payload / f"data/manifests/{source}.json")
        receipt = dict(source=source, lane=args.lane, device=torch.cuda.get_device_name(),
                       torch=str(torch.__version__), cuda=torch.version.cuda,
                       code=digest(Path(__file__)), protocol=SPEC, baseline=digest(path / "run-spec.json"),
                       folds={})
        rows = []
        for key, split in splits.items():
            fold = int(key)
            test = [g for g in groups if split[str(g.id)] == "test"]
            models, weights, (mu, sd) = models_for(registry, path, spec, fold, source, args.lane, device)
            meta, raw, lengths, skipped = episodes(source, fold, test)
            print(source, fold, len(lengths), "episodes,", len(raw), "cell windows", flush=True)
            sizes = torch.tensor([r["cells"] for r in meta], device=device)
            past = ((torch.as_tensor(raw[:, :7], device=device) - mu) / sd).float()
            prior, priorities, ranks = decide(models, past, frame, sizes, lengths)
            # Only the evaluator receives the speculative eighth read and future frames.
            later = ((torch.as_tensor(raw[:, 7:], device=device) - mu) / sd).float()
            n, read, pre, post = evaluate(models, prior, torch.cat((past, later[:, :1]), 1),
                                          later[:, 1:], frame, sizes)
            values = torch.column_stack((n, read, ranks, priorities, pre, post)).tolist()
            for row, (count, got, *v) in zip(meta, values, strict=True):
                row.update(scored=int(count), measured=int(got))
                for j, name in enumerate(RULES):
                    row[f"rank_{name}"] = int(v[j])
                    row[f"priority_{name}"] = v[j + len(RULES)]
                for j, name in enumerate(MODELS):
                    row[f"before_{name}"] = v[j + 2 * len(RULES)]
                    row[f"after_{name}"] = v[j + 2 * len(RULES) + len(MODELS)]
            rows.extend(meta)
            receipt["folds"][key] = dict(weights=weights, acquisition_windows=len(lengths),
                                          too_few_candidates=skipped, cell_windows=len(raw))
            del prior, raw, past, later, models
        out = folder / (source + ".csv")
        save(out, rows)
        receipt.update(seconds=round(perf_counter() - started, 2), scores=digest(out))
        (folder / (source + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
        print(source, "saved", len(rows), "candidate rows in", receipt["seconds"], "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, default=Path("persistent/biowm-share/payload"))
    parser.add_argument("--lane", choices=["primary", "replay"], required=True)
    parser.add_argument("--sources", nargs="+", choices=list(SOURCES), default=["S06", "S07", "S05"])
    run(parser.parse_args())
