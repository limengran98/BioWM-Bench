"""Audit and score S09 ERK prefixes against same-cell fixed protein endpoints."""

import argparse
from dataclasses import dataclass
import fcntl
from hashlib import sha256
from pathlib import Path
import re
from statistics import NormalDist, mean
from zipfile import ZipFile

import h5py
import numpy as np
import torch

from .bergen_benchmark import RIDGE, write_json
from .evidence import read_document
from .prefix_models import runtime_lock
from .s09_benchmark import FRAMES, MINIMUM_PREFIX_FRAMES, REPLICATES, S09, replicate_evidence


AUTHOR_FILES = {
    "Figure_script.m": "7aead76b3d8dd091f736d60f688b92feac614a9149ee9374e717b8200b2157e5",
    "functions/get_cancer_stains.m": "ff387f2e918cac0424a94d0a72b19716465e9d5de42b046d30d390eaeee6e672",
    "functions/putbackmoviedata.m": "35b3b7b4c4704e7bea36a6812380307d1d52a360ce1b476f426b0ac2633718ed",
    "functions/cancer_ERKETG_removenegs.m": "e16326e88cfc5a0f87f5fd4481cc387de0ee59468129799b5585a6a12d2a6145",
}
ROUNDS = 11
HISTORY_BINS = 5
FITTING_QUANTILES = (0.001, 0.25, 0.5, 0.75, 0.999)
STANDARD_NORMAL = NormalDist()
STANDARD_NORMAL_IQR = STANDARD_NORMAL.inv_cdf(0.75) - STANDARD_NORMAL.inv_cdf(0.25)
METHODS = ("training_median", "last_frame_ridge", "prefix_ridge")


@dataclass(frozen=True)
class PairedReplicate:
    id: str
    wells: np.ndarray
    features: np.ndarray
    targets: np.ndarray


def marker_columns(author_archive):
    with ZipFile(author_archive) as archive:
        code = {name: archive.read("Code_files/MATLABfiles/" + name) for name in AUTHOR_FILES}
    if {name: sha256(value).hexdigest() for name, value in code.items()} != AUTHOR_FILES:
        raise ValueError("The S09 author code differs from the audited Figshare release")
    text = code["functions/get_cancer_stains.m"].decode()
    markers = []
    for channel in ("or", "cy"):
        assignment = re.search(rf"(?m)^{channel}_stains\s*=\s*\{{([^}}]+)\}};", text)
        names = re.findall(r"'([^']+)'", assignment[1])
        if len(names) != ROUNDS:
            raise ValueError("Unexpected number of S09 staining rounds")
        markers.append(names)
    columns = [(f"{label}_{compartment}", field, round_index)
               for fields, compartment in ((('orangen', 'cy5n'), 'nuc'), (('orangec', 'cy5c'), 'cyt'))
               for field, names in zip(fields, markers, strict=True) for round_index, label in enumerate(names)]
    selection = re.search(r"(?m)^fulldatamat_indices\s*=\s*\[([^\]]+)\];", text)
    selected = tuple(columns[int(index) - 1] for index in re.findall(r"\d+", selection[1]))
    if len(selected) != 19 or len({column[0] for column in selected}) != 19:
        raise ValueError("Expected the 19 distinct author-selected S09 protein endpoints")
    return selected


def history_features(prefix):
    bins = np.array_split(prefix, HISTORY_BINS, axis=0)
    return np.column_stack([prefix[-1], *(np.median(block, axis=0) for block in bins)])


def read_paired(source, audit, columns, *, full_history=False):
    replicate = audit["replicate"]
    expected_wells = {row["well"]: row for row in audit["wells"]}
    all_features, all_targets, all_wells, well_counts = [], [], [], []
    with h5py.File(source.local_path, "r") as archive:
        groups = archive[f"d{replicate}"]
        if groups.shape not in ((96, 1), (1, 96)) or groups.attrs.get("MATLAB_class") != b"cell":
            raise ValueError("Expected the published S09 plate geometry")
        refs = groups[()].ravel()
        for slot, reviewed in sorted(expected_wells.items()):
            well = archive[refs[slot - 1]]
            ids = well["cellindex"][()].ravel()
            tracks = reviewed["tracks"]
            if (len(ids) != tracks or not np.isfinite(ids).all() or (ids <= 0).any()
                    or not np.equal(ids, np.floor(ids)).all() or len(np.unique(ids)) != tracks):
                raise ValueError(f"Movie row identities are invalid in S09 replicate {replicate} well {slot}")
            data = well["data"]
            if data["ekar"].shape != (FRAMES, tracks):
                raise ValueError(f"S09 ERK axes differ in replicate {replicate} well {slot}")
            channels = {field: data[field][()] for field in {column[1] for column in columns} | {"x", "y"}}
            if any(channel.shape != (ROUNDS, tracks) for channel in channels.values()):
                raise ValueError(f"S09 endpoint axes differ in replicate {replicate} well {slot}")
            prefix = data["ekar"][:MINIMUM_PREFIX_FRAMES]
            visible = np.isfinite(prefix).all(axis=0)
            if int(visible.sum()) != reviewed["contiguous_151_frame_prefix"]:
                raise ValueError(f"S09 prefix membership differs in replicate {replicate} well {slot}")
            coordinates = np.isfinite(channels["x"]) & np.isfinite(channels["y"])
            targets = np.column_stack([np.where(coordinates[round_index, visible],
                                                channels[field][round_index, visible], np.nan)
                                       for _, field, round_index in columns])
            targets[~np.isfinite(targets)] = np.nan
            observed = np.isfinite(targets)
            well_counts.append({"well": slot, "prefixes": int(visible.sum()),
                                "paired_cells": int(observed.any(axis=1).sum()),
                                "marker_counts": observed.sum(axis=0).tolist(),
                                "negative_marker_counts": (targets < 0).sum(axis=0).tolist()})
            history = prefix[:, visible]
            all_features.append(history.T if full_history else history_features(history))
            all_targets.append(targets)
            all_wells.append(np.full(int(visible.sum()), slot, dtype=np.int64))
    group = PairedReplicate(f"replicate-{replicate}", np.concatenate(all_wells),
                            np.concatenate(all_features), np.concatenate(all_targets))
    return group, well_counts


def fit_transform(training, values):
    lower, q1, median, q3, upper = torch.quantile(training, training.new_tensor(FITTING_QUANTILES), dim=0)
    scale = (q3 - q1) / STANDARD_NORMAL_IQR
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("S09 training IQR must be finite and positive")
    parameters = (lower, median, scale, upper)
    train_x = (training.clamp(lower, upper) - median) / scale
    test_x = (values.clamp(lower, upper) - median) / scale
    return train_x, test_x, parameters


def fit_ridge(features, targets):
    penalty = RIDGE * torch.eye(features.shape[1], device=features.device, dtype=features.dtype)
    penalty[0, 0] = 0
    count = len(targets)
    return torch.linalg.solve(features.T @ features / count + penalty, features.T @ targets / count)


def score_fold(train, test, labels, device):
    def on_gpu(values):
        return torch.as_tensor(values, device=device, dtype=torch.float64)

    train_features = torch.cat([on_gpu(group.features) for group in train])
    train_targets = torch.cat([on_gpu(group.targets) for group in train])
    test_targets = on_gpu(test.targets)
    train_x, test_x, params = fit_transform(train_features, on_gpu(test.features))
    design = [torch.column_stack((x.new_ones(len(x)), x)) for x in (train_x, test_x)]
    wells = torch.as_tensor(test.wells, device=device)
    membership = torch.eye(97, device=device, dtype=torch.float64)[wells]
    markers, models = {}, {}
    for index, label in enumerate(labels):
        measured_train = train_targets[:, index].isfinite()
        measured_test = test_targets[:, index].isfinite()
        raw_train = train_targets[measured_train, index]
        raw_test = test_targets[measured_test, index]
        lower, q1, median, q3, upper = torch.quantile(raw_train, raw_train.new_tensor(FITTING_QUANTILES))
        scale = (q3 - q1) / STANDARD_NORMAL_IQR
        if not torch.isfinite(scale) or scale <= 0 or not len(raw_test):
            raise ValueError(f"S09 endpoint {label} lacks a training scale or held-out pairs")
        fit_target = (raw_train.clamp(lower, upper) - median) / scale
        reference = (raw_test - median) / scale
        weights = [fit_ridge(design[0][measured_train, :width], fit_target) for width in (2, design[0].shape[1])]
        predictions = [raw_test.new_zeros(len(raw_test)), *(design[1][measured_test, :len(beta)] @ beta for beta in weights)]
        aligned_wells = membership[measured_test]
        counts = aligned_wells.sum(dim=0)
        present = counts > 0
        errors = [(((predicted - reference).abs() @ aligned_wells)[present] / counts[present]).mean()
                  for predicted in predictions]
        markers[label] = {"training_pairs": len(raw_train), "test_pairs": len(raw_test),
                          "test_negative_pairs": int((raw_test < 0).sum()), "test_wells": int(present.sum()),
                          "normalized_mae": dict(zip(METHODS, map(float, errors), strict=True))}
        models[label] = {"target_median": float(median), "target_scale": float(scale),
                         "target_fit_limits": [float(lower), float(upper)],
                         "coefficients": {method: beta.tolist() for method, beta in zip(METHODS[1:], weights, strict=True)}}
    metrics = {method: mean(row["normalized_mae"][method] for row in markers.values()) for method in METHODS}
    return {"held_out": test.id, "markers": markers, "normalized_mae": metrics}, {
        "history_transform": dict(zip(("lower", "median", "scale", "upper"), (value.tolist() for value in params),
                                      strict=True)), "markers": models}


def run(manifest, author_archive, output):
    device, lock = runtime_lock("B03", "cuda")
    source_manifest = read_document(manifest)
    if source_manifest["source_id"] != "S09":
        raise ValueError("Expected the S09 acquisition manifest")
    store = manifest.parents[3]
    columns = marker_columns(author_archive)
    names = tuple(column[0] for column in columns)
    evidence = [replicate_evidence(store, replicate) for replicate in REPLICATES]
    paired = [read_paired(file, reviewed, columns) for file, reviewed in evidence]
    groups = {group.id: group for group, _ in paired}
    cuts = S09().assignments(groups.values())
    write_json(output / "run-spec.json", {"source": "S09", "task": "A3", "methods": METHODS,
               "variant": "fret_to_paired_protein", "scope": "Cancer cohort from the three inspected MAT members.",
               "source_sha256": {file.local_path.name: file.sha256 for file, _ in evidence},
               "author_code_sha256": AUTHOR_FILES, "marker_columns": columns, "history_frames": MINIMUM_PREFIX_FRAMES,
               "history_features": "last frame and medians of five contiguous bins of the observed prefix",
               "label_rule": "Finite author pre-normalization intensity plus coordinates in the same round.",
               "fit_quantiles": FITTING_QUANTILES, "ridge": RIDGE,
               "metric": "Training IQR/normal-IQR scaled MAE, equal weighting of cells per well, wells per marker, "
                         "markers per fold and held-out replicates overall.", "splits": cuts}, freeze=True)
    lock["packages"]["h5py"] = h5py.__version__
    write_json(output / "runtime-lock.json", lock, freeze=True)
    write_json(output / "paired-coverage.json", {group.id: rows for group, rows in paired})
    folds = {}
    for key, split in cuts.items():
        train = [groups[name] for name, partition in split.items() if partition == "train"]
        test = next(groups[name] for name, partition in split.items() if partition == "test")
        scores, weights = score_fold(train, test, names, device)
        folds[key] = scores
        write_json(output / f"fold-{key}.metrics.json", scores)
        write_json(output / f"fold-{key}.ridge.json", weights)
        print(f"S09 A3 fold {key}, normalized MAE {scores['normalized_mae']}", flush=True)
    aggregate = {method: mean(row["normalized_mae"][method] for row in folds.values()) for method in METHODS}
    write_json(output / "summary.json", {"folds": folds, "equal_replicate_macro_mae": aggregate})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--author-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.manifest.resolve(), args.author_archive, args.output)


if __name__ == "__main__":
    main()
