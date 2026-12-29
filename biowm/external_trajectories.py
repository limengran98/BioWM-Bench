"""External trajectory predictions from the acquisition manifests, without trained models.

Only preparation imports the original study readers. All subsequent steps use NumPy.
The row order and reductions follow scripts/reconstruction/forecast.py.
"""
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .external_benchmark import new_directory, load_arrays, require_same_ids, sha256
from .external_scores import read_submission


def prefix_windows(group):
    slices, tracks = [], []
    for start in group.starts:
        selected = np.flatnonzero(group.eligible(start))
        slices.append(group.values[selected, start:start + 12])
        tracks.append(selected)
    return np.concatenate(slices), np.concatenate(tracks)


def prefix_folds(source, manifest):
    from .prefix_forecast import normalization
    if source in ("S01", "S05", "M01"):
        from importlib import import_module
        study = import_module(f".{source.lower()}_benchmark", __package__)
        _, groups = study.load_source(manifest)
        keys = study.REPLICATES if source == "M01" else study.FOLDS
        splits = [study.membership(groups, key) for key in keys]
    else:
        from .registry import Registry
        reader = Registry.load().dataset_adapter(source)
        _, groups, _ = reader.load(manifest)
        splits = list(reader.assignments(groups).values())

    for index, split in enumerate(splits, 1):
        center, scale = normalization([g for g in groups if split[str(g.id)] == "train"])
        rows = []
        for g in groups:
            bucket = g.replicate if source == "S05" else g.id
            rows.append((split[str(g.id)], bucket, *prefix_windows(g), None))
        yield str(index), rows, center, scale


def light_folds(manifest):
    from . import s02_benchmark as study
    fields, entry = study.load_acquired(manifest, 4)
    if entry["sha256"] != "ca2bee5a5ac5f3b4d51d794faa9dcd75410a2512fa29f26155f3aaba15fd2317":
        raise ValueError("Expected S02 v1.1")
    for fold in range(1, 6):
        center, scale = study.fit_scale([f for f in fields if f.replicate != fold])
        rows = []
        for f in fields:
            data = np.vstack([f.ratios[:, i:i+30] for i in f.starts])[:, :, None]
            plan = np.repeat([f.pulses[i:i+30] for i in f.starts], len(f.cells), axis=0)
            tracks = np.tile(np.arange(len(f.cells)), len(f.starts))
            rows.append(("test" if f.replicate == fold else "train", f.file_id, data, tracks, plan))
        yield str(fold), rows, center, scale


def salt_folds(manifest):
    from . import bergen
    for fold in (1, 2, 3):
        _, _, tracks = bergen.prepare_fold(manifest, fold)
        colonies = {}
        for cell, t in enumerate(tracks):
            values, cells, actions = colonies.setdefault(t.colony_id, ([], [], []))
            for i in bergen.origins(t):
                values.append(t.values[i-7:i+7])
                cells.append(cell)
                actions.append(np.arange(i-7, i+7) * bergen.FRAME_MINUTES >= bergen.SALT_MINUTE)
        parts = {t.colony_id: ("test" if t.replicate == fold else "train") for t in tracks}
        rows = [(parts[name], name.rsplit("/", 1)[0], np.asarray(values, dtype=np.float32),
                 np.asarray(cells), np.asarray(actions, dtype=np.float32))
                for name, (values, cells, actions) in colonies.items() if cells]
        # The M03 transform uses training histories only, including their original repetitions.
        train = np.concatenate([v[:, :8] for role, _, v, _, _ in rows if role == "train"]).reshape(-1, 2)
        yield str(fold), rows, np.nanmean(train, 0), np.nanstd(train, 0)


def pack(rows, role, center, scale, history_frames):
    windows, plans, groups = [], [], []
    buckets = {}
    offset = 0
    for i, (split, bucket, values, tracks, plan) in enumerate(rows):
        if split != role or not len(tracks):
            continue
        windows.append(((values - center) / scale).astype(np.float32))
        if plan is not None:
            plans.append(plan)
        _, inverse = np.unique(tracks, return_inverse=True)
        groups.append(np.column_stack((inverse + offset, np.full(len(tracks), i),
                                      np.full(len(tracks), buckets.setdefault(bucket, len(buckets))))))
        offset += int(inverse.max()) + 1
    values = np.concatenate(windows)
    visible = dict(id=np.arange(len(values)), history=values[:, :history_frames])
    if plans:
        visible["plan"] = np.concatenate(plans)
    labels = dict(id=visible["id"], target=values[:, history_frames:], groups=np.concatenate(groups))
    return visible, labels


def persistence(history, horizon):
    index = np.where(np.isfinite(history), np.arange(history.shape[1])[None, :, None], -1).max(axis=1)
    last = np.take_along_axis(history, index.clip(0)[:, None, :], axis=1)
    return np.repeat(np.where(index[:, None, :] < 0, 0., last), horizon, axis=1)


def nmae(points, labels):
    truth, groups = labels["target"], labels["groups"]
    if points.shape != truth.shape or not np.isfinite(points).all():
        raise ValueError("invalid trajectory prediction")
    n = np.isfinite(truth).sum(axis=(1, 2))
    valid = n > 0
    if not valid.any():
        raise ValueError("no observed trajectory targets")
    # Future missingness is never used to filter the visible submission IDs.
    error = np.nansum(abs(points[valid].astype(np.float32) - truth[valid]), axis=(1, 2)) / n[valid]
    groups = groups[valid]
    for _ in range(3):
        _, first, inverse = np.unique(groups[:, 0], return_index=True, return_inverse=True)
        error = np.bincount(inverse, weights=error) / np.bincount(inverse)
        groups = groups[first, 1:]
    result = float(error.mean())
    if not np.isfinite(result):
        raise ValueError("nonfinite trajectory error")
    return result


def view_names(spec):
    return ("before", "after") if spec["reveal_frames"] else ("after",)


def check_reference(spec, fold, view, predictions, labels):
    value = nmae(predictions, labels)
    expected = spec["folds"][fold]["before" if view == "before" else "reference"]
    if not isclose(value, expected, rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError(f"{spec['source_id']} fold {fold} {view}: persistence {value} != {expected}")
    return value


def prepare(spec, archive, output):
    source = spec["source_id"]
    if archive is None:
        raise ValueError("Use --archive with an acquisition manifest or a prepared data root")
    manifest = archive / "data" / "manifests" / (source + ".json") if archive.is_dir() else archive
    manifest = manifest.resolve(strict=True)
    frames, reveal = spec["history_frames"], spec["reveal_frames"]
    iterator = (light_folds(manifest) if source == "S02" else salt_folds(manifest) if source == "M03"
                else prefix_folds(source, manifest))
    with new_directory(output) as staging:
        files, observed = {}, []
        for fold, rows, center, scale in iterator:
            observed.append(fold)
            if not np.isfinite(center).all() or not np.isfinite(scale).all() or (np.asarray(scale) <= 0).any():
                raise ValueError("Invalid training statistics")
            folder = staging / f"fold-{fold}"
            folder.mkdir()
            def save(view, data):
                dest = folder / (view + ".npz")
                np.savez(dest, **data)
                files[dest.relative_to(staging).as_posix()] = sha256(dest)
            inputs, labels = pack(rows, "test", center, scale, frames)
            save("labels", labels)
            for view in view_names(spec):
                data = dict(inputs)
                if view == "before":
                    data["history"] = inputs["history"].copy()
                    data["history"][:, -reveal:] = np.nan
                points = persistence(data["history"], spec["horizon_frames"])
                check_reference(spec, fold, view, points, labels)
                save(view, data)
            train, answers = pack(rows, "train", center, scale, frames)
            save("train", dict(**train, target=answers["target"], groups=answers["groups"],
                               center=center, scale=scale))
        if observed != list(spec["folds"]):
            raise ValueError(f"{source}: unexpected fold set")
        receipt = dict(release=spec, acquisition_manifest_sha256=sha256(manifest), files=files)
        (staging / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def baseline(bundle, manifest, output):
    spec = manifest["release"]
    with new_directory(output) as staging:
        for fold in spec["folds"]:
            submission = {}
            for view in view_names(spec):
                x = load_arrays(bundle, manifest, fold, view)
                require_same_ids(submission.setdefault("id", x["id"]), x["id"])
                submission[view] = persistence(x["history"], spec["horizon_frames"])
            np.savez(staging / f"fold-{fold}.npz", **submission)


def evaluate(bundle, manifest, predictions, model, track, external_data):
    spec = manifest["release"]
    folds, hashes = [], {}
    for fold in spec["folds"]:
        path = predictions / f"fold-{fold}.npz"
        train = f"fold-{fold}/train.npz"
        if sha256(bundle / train) != manifest["files"][train]:
            raise ValueError(f"bundle checksum mismatch: {train}")
        labels = load_arrays(bundle, manifest, fold, "labels")
        views = view_names(spec)
        points = read_submission(path, labels["id"], dict.fromkeys(views, labels["target"]))
        hashes[fold] = sha256(path)
        row = dict(fold=int(fold), examples=len(labels["id"]))
        for view in views:
            x = load_arrays(bundle, manifest, fold, view)
            require_same_ids(labels["id"], x["id"])
            ref = persistence(x["history"], spec["horizon_frames"])
            row[f"persistence_{view}_nmae"] = check_reference(spec, fold, view, ref, labels)
            row[f"model_{view}_nmae"] = nmae(points[view], labels)
        row["advantage_after_nmae"] = row["persistence_after_nmae"] - row["model_after_nmae"]
        if "before" in views:
            for key in ("model", "persistence"):
                row[key+"_gain_nmae"] = row[key+"_before_nmae"] - row[key+"_after_nmae"]
            row["extra_gain_nmae"] = row["model_gain_nmae"] - row["persistence_gain_nmae"]
        folds.append(row)
    summary = {}
    for key in folds[0]:
        if key.endswith("_nmae"):
            values = [row[key] for row in folds]
            summary[key] = dict(mean=mean(values), sample_sd=stdev(values))
    return dict(release_id=spec["release_id"], task=spec["task"], paper_task=spec["paper_task"],
                source_id=spec["source_id"], metric=spec["metric"], model=model, track=track,
                external_data=external_data, scored_folds=len(folds), bundle_manifest_sha256=sha256(bundle / "manifest.json"),
                predictions_sha256=hashes, folds=folds, summary=summary)
