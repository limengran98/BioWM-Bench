"""Build the small, normalized public evaluation panels from the original studies.

Run from a checkout with the pinned input files. The distributed panels contain
numeric measurements and split identifiers, never fitted weights or predictions.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from biowm.external_benchmark import read_json, sha256


def population(root):
    from biowm.m04_benchmark import case_metadata

    spec = read_json(root / "run-spec.json")
    if sha256(root / "run-spec.json") != "9a906ff4636e923feae84068a733989a61455b338aae54b14e928c18dc53f7d5":
        raise ValueError("Use the frozen M04 well-clock split")
    matrices = {}
    for name, digest in spec["arrays"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Invalid M04 archive: {name}")
        with np.load(root / name, allow_pickle=False) as raw:
            matrices.update(raw)
    for fold in (1, 2):
        train, test = (list(case_metadata(spec, fold, role)) for role in ("train", "test"))
        origins = {w: matrices[x["key"]] for w, x, y in train}
        pool = np.concatenate([*origins.values(), *(matrices[y["key"]] for w, x, y in train)])
        scale = np.std(pool, axis=0, dtype=np.float64).astype(np.float32)
        result = {"scale": scale, "features": spec["features"]}
        for role, cases in (("train", train), ("test", test)):
            inputs, targets = [], []
            for i, (well, x, y) in enumerate(cases):
                initial, observed = (matrices[row["key"]] / scale for row in (x, y))
                if role == "test":
                    rng = np.random.default_rng(20261122 + fold + i)
                    initial = initial[rng.choice(len(initial), 128, replace=len(initial) < 128)]
                    observed = observed[rng.choice(len(observed), min(len(observed), 128), replace=False)]
                inputs.append(initial)
                targets.append(observed)
            result[role + "_well"] = [w for w, x, y in cases]
            result[role + "_hours"] = [(y["minute"] - x["minute"]) / 60 for w, x, y in cases]
            for name, values in (("initial", inputs), ("future", targets)):
                key = role + "_" + name
                result[key] = np.concatenate(values)
                result[key + "_size"] = list(map(len, values))
        yield fold, result


def plates(root, transfer):
    for fold in range(1, 15):
        folder = root / "folds" / f"plate{fold}" / "inputs"
        spec = read_json(folder / "run-spec.json")
        if sha256(folder / "inputs.npz") != spec["input_sha256"] or spec["query_plate"] != f"plate{fold}":
            raise ValueError("Invalid Tahoe plate")
        groups = spec["groups"]
        query = [i for i, g in enumerate(groups) if g.get("cohort", "query") == "query"]
        retention = [i for i, g in enumerate(groups) if g.get("cohort") == "retention"]
        if len(query) != 16 or len(retention) != (0 if transfer else 16):
            raise ValueError("Unexpected Tahoe panel size")
        roles = ["query", "support"] if transfer else ["query", "feedback_1", "feedback_2", "retention"]
        data = {"genes": spec["genes"], "group": query}
        with np.load(folder / "inputs.npz", allow_pickle=False) as arrays:
            data["fit"] = np.stack([arrays[f"{i}_fit"] for i in query])
            if retention:
                data["retention_fit"] = np.stack([arrays[f"{i}_fit"] for i in retention])
            for role in roles:
                rows = retention if role == "retention" else query
                for suffix in ("", "_controls"):
                    key = role + suffix
                    data[key] = np.stack([arrays[f"{i}_{key}"] for i in rows])
        yield fold, data


def votes(future, visible):
    """Count hits for each candidate time. No peak-based filtering of input rows."""
    complete = np.isfinite(future).all(1)
    masked = np.where(np.isfinite(future), future, -np.inf)
    peak, top = masked.argmax(1), masked.max(1)
    eligible = visible & complete & (peak > 0) & (peak < future.shape[1] - 1)
    eligible &= (masked == top[:, None]).sum(1) == 1
    eligible &= top >= np.maximum(masked[:, 0], masked[:, -1]) + 0.25
    hits = (abs(peak[eligible, None] - np.arange(future.shape[1])) <= 1).sum(0)
    return hits, int(eligible.sum())


def timing_rows(rows):
    keys = ("unit", "strain", "channel", "origin", "plan", "history", "hits", "peaks", "training")
    return dict(zip(keys, zip(*rows), strict=True))


def s02(manifest):
    from biowm import s02_benchmark as study

    fields, entry = study.load_acquired(manifest, 4)
    if entry["sha256"] != "ca2bee5a5ac5f3b4d51d794faa9dcd75410a2512fa29f26155f3aaba15fd2317":
        raise ValueError("Expected S02 v1.1")
    for fold in range(1, 6):
        center, scale = study.fit_scale([f for f in fields if f.replicate != fold])
        rows = []
        for f in fields:
            z = (f.ratios - center) / scale
            for start in f.starts:
                history = f.ratios[:, start:start + 15].astype(float)
                visible = np.isfinite(history[:, -1])
                measured = (history[visible] - center) / scale
                features = np.nansum(measured, 0) / np.maximum(1, np.isfinite(measured).sum(0))
                count, n = votes(z[:, start + 15:start + 30], visible)
                rows.append((f.file_id, "MCF10A", "ERK", f.minutes[start + 14], f.pulses[start:start + 30],
                             features, count, n, f.replicate != fold))
        yield fold, timing_rows(rows)


def m03(manifest):
    from biowm import bergen as study

    for fold in range(1, 4):
        info, files, tracks = study.prepare_fold(manifest, fold)
        groups = defaultdict(list)
        training = []
        for track in tracks:
            for i in study.origins(track):
                window = np.asarray(track.values[i - 7:i + 7], dtype=np.float32)
                groups[track.colony_id, i, track.replicate].append(window)
                if track.replicate != fold:
                    training.extend(window[:8])
        center, scale = np.nanmean(training, 0), np.nanstd(training, 0)
        rows = []
        for (unit, i, rep), windows in groups.items():
            z = (np.stack(windows) - center) / scale
            plan = (np.arange(i - 7, i + 7) * study.FRAME_MINUTES >= study.SALT_MINUTE).astype(int)
            history = z[:, :8].astype(float)
            features = (np.nansum(history, 0) / np.maximum(1, np.isfinite(history).sum(0))).ravel()
            for c, channel in enumerate(study.FEATURES):
                visible = np.isfinite(z[:, 7, c])
                if visible.any():
                    count, n = votes(z[:, 8:, c], visible)
                    rows.append((unit, unit.split("/")[0], channel, i * study.FRAME_MINUTES, plan,
                                 features, count, n, rep != fold))
        yield fold, timing_rows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["M04", "O09-E", "O09-FG", "M03", "S02"])
    parser.add_argument("source", type=Path, help="M04 preparation, O09 panel root, or timing acquisition manifest")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.panel.startswith("O09"):
        rows = plates(args.source, args.panel == "O09-E")
    else:
        rows = {"M04": population, "M03": m03, "S02": s02}[args.panel](args.source)
    arrays = {f"{fold}_{k}": v for fold, row in rows for k, v in row.items()}
    with args.output.open("xb") as out:
        np.savez_compressed(out, **arrays)
    print(args.output, sha256(args.output))


if __name__ == "__main__":
    main()
