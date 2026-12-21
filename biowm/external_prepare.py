"""Build frozen trajectory bundles with the report's existing adapters."""

import json
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

import numpy as np

from .external_benchmark import new_directory, release_spec, sha256
from .prefix_forecast import HISTORY, HORIZON, normalization
from .s04_benchmark import S04


def download_archive(path, entry):
    total = 0
    request = Request(entry["url"], headers={"User-Agent": "BioWM-Bench/0.1 benchmark dataset retrieval"})
    with urlopen(request, timeout=60) as response, path.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > entry["bytes"]:
                raise ValueError("download exceeds the pinned archive size")
            output.write(chunk)


def load_source(archive, work, spec):
    entry = spec["archive"]
    source = spec["source_id"]
    raw = work / "raw" / source / entry["file"]
    raw.parent.mkdir(parents=True)
    if archive is None:
        download_archive(raw, entry)
    else:
        raw.symlink_to(archive.resolve(strict=True))

    manifest = work / "manifests" / f"{source}.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({
        "source_id": source, "acquisition_status": "acquired",
        "files": [{"file": entry["file"], "bytes": entry["bytes"],
                   "upstream_url": entry["url"], "sha256": entry["sha256"]}],
    }), encoding="utf-8")
    if source == "S07":
        from .s07_benchmark import S07

        adapter = S07()
    else:
        adapter = S04()
    if (adapter.version, adapter.features, adapter.frame_minutes, HISTORY, HORIZON, HORIZON) != (
        spec["source_version"], (spec["feature"],), spec["frame_minutes"],
        spec["history_frames"], spec["horizon_frames"], spec["stride_frames"]
    ):
        raise ValueError(f"{source} adapter does not match the release specification")
    _, groups, _ = adapter.load(manifest)
    assignments = {
        fold: {**dict.fromkeys(entry["train"], "train"), entry["test"]: "test"}
        for fold, entry in spec["folds"].items()
    }
    if adapter.assignments(groups) != assignments:
        raise ValueError(f"{source} acquisitions do not match the release's frozen folds")
    return {group.id: group for group in groups}


def write_fold(path, train, test, frame_minutes):
    path.mkdir()
    lengths = [group.values.shape[1] for group in train]
    max_length = max(lengths)
    sizes = [len(group.values) for group in train]
    train_groups = np.repeat([group.id for group in train], sizes)
    train_values = np.concatenate([
        np.pad(group.values[:, :, 0], ((0, 0), (0, max_length - length)), constant_values=np.nan)
        for group, length in zip(train, lengths)
    ])
    train_data = {"values": train_values, "acquisition": train_groups}
    if len(set(lengths)) > 1:
        train_data["frames"] = np.repeat(lengths, sizes)
    np.savez_compressed(path / "train.npz", **train_data)

    windows, cells, minutes = [], [], []
    for start in test.starts:
        selected = np.flatnonzero(test.eligible(start))
        windows.append(test.values[selected, start:start + HISTORY + HORIZON, 0])
        cells.append(selected)
        origin = test.first_minute + (start + HISTORY - 1) * frame_minutes
        minutes.append(np.full(len(selected), origin))
    values = np.concatenate(windows)
    cell = np.concatenate(cells)
    origin = np.concatenate(minutes)
    ids = np.arange(len(values), dtype=np.int64)
    history, target = values[:, :HISTORY], values[:, HISTORY:]
    np.savez_compressed(path / "after.npz", id=ids, origin_minute=origin, history=history)
    hidden = history.copy()
    hidden[:, -1] = np.nan
    np.savez_compressed(path / "before.npz", id=ids, origin_minute=origin, history=hidden)
    np.savez_compressed(path / "labels.npz", id=ids, cell=cell, target=target)
    scored = np.isfinite(target).any(axis=1)
    return int(scored.sum()), len(np.unique(cell[scored])), int((~scored).sum())


def prepare_bundle(archive, output, source):
    spec = release_spec(source)
    with new_directory(output) as staging, tempfile.TemporaryDirectory(dir=staging.parent) as work:
        groups = load_source(archive, Path(work), spec)
        fold_scaling = {}
        for fold, entry in spec["folds"].items():
            train = [groups[date] for date in entry["train"]]
            test = groups[entry["test"]]
            center, scale = normalization(train)
            counts = write_fold(staging / f"fold-{fold}", train, test, spec["frame_minutes"])
            if counts != (entry["scored_windows"], entry["scored_cells"], entry.get("windows_without_truth", 0)):
                raise ValueError(f"fold {fold}: scoring cohort differs from the frozen report")
            fold_scaling[fold] = {"center": float(center[0]), "scale": float(scale[0])}
        files = {path.relative_to(staging).as_posix(): sha256(path) for path in sorted(staging.glob("fold-*/*.npz"))}
        (staging / "manifest.json").write_text(json.dumps({
            "release": spec, "normalization": fold_scaling, "files": files,
        }, indent=2) + "\n", encoding="utf-8")
