"""Freeze the KCl population forecast inputs from the verified GEO archive."""

import argparse
from dataclasses import dataclass
import fcntl
from functools import lru_cache, partial
import gzip
import hashlib
from importlib import metadata
from itertools import zip_longest
import json
from pathlib import Path
import platform
import tarfile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
import torch

from .bergen_benchmark import write_json
from .interfaces import (Action, DataCard, ObservationBlock, ObservedTarget, SourceCounts, SourceFile,
                         TaskCard, build_prediction_request)


ACCESSIONS = {0: "GSM4512669", 15: "GSM4512670", 30: "GSM4512671", 60: "GSM4512672", 120: "GSM4512673"}
FOLDS = {60: (0, 15, 30), 120: (0, 15, 30, 60)}
VERSION = "GSE141851-processed-supplement"
CONVERSION = "o02-kcl-a2-v1"
VARIANT = "held_out_time_extrapolation"
MEASUREMENT = "whole_transcriptome"
GENE_COUNT = 128
FIT_CELLS_PER_TIME = 512
SCORED_CELLS = 256
SEED = 20261122
SCNODE_REVISION = "ba55e8ddecfb74874047517952ab799326b4126d"
SCNODE_SETTINGS = {"latent_dim": 16, "enc_latent_list": [64], "dec_latent_list": [64],
                   "drift_latent_size": [64], "ode_method": "rk4"}
SCNODE_TRAINING = {"latent_coeff": 0.2, "epochs": 1, "iters": 64, "batch_size": 64,
                   "lr": 0.001, "pretrain_iters": 100}
MIOFLOW_REVISION = "4e79ada3ce96feeb3f51ba02c7d999e095eaf7e8"
MIOFLOW_MODEL = {"hidden_dim": 64, "use_cuda": False, "use_sde": False}
MIOFLOW_TRAINING = {"n_epochs": 30, "sample_size": 64, "learning_rate": 0.001}
GAGA_SETTINGS = {"latent_dim": 2, "encoder_epochs": 20, "decoder_epochs": 20,
                 "batch_size": 128, "device": "cpu"}
PHATE_SETTINGS = {"n_components": 2, "knn": 10, "n_landmark": 512, "n_jobs": 1, "verbose": False}
PCA_COMPONENTS = 30


@dataclass
class Population:
    cells: tuple
    genes: tuple
    expression: csr_matrix
    counts: int


def read_population(archive, accession, minute):
    prefix = f"{accession}_Neu-Kcl-{minute}min"
    with gzip.open(archive.extractfile(prefix + "_C.txt.gz"), "rt") as labeled, gzip.open(
        archive.extractfile(prefix + "_T.txt.gz"), "rt"
    ) as unlabeled:
        cells = tuple(labeled.readline().rstrip("\r\n").split("\t"))
        if tuple(unlabeled.readline().rstrip("\r\n").split("\t")) != cells:
            raise ValueError(f"inconsistent cell identifiers for {accession}")
        if "" in cells or len(cells) != len(set(cells)):
            raise ValueError(f"empty or duplicate cell identifiers for {accession}")
        genes, indices, counts, pointers = [], [], [], [0]
        for c_row, t_row in zip_longest(labeled, unlabeled):
            if c_row is None or t_row is None:
                raise ValueError(f"inconsistent gene counts for {accession}")
            gene, _, c_values = c_row.partition("\t")
            t_gene, _, t_values = t_row.partition("\t")
            c = np.fromstring(c_values, sep="\t", dtype=np.int32)
            t = np.fromstring(t_values, sep="\t", dtype=np.int32)
            if gene != t_gene or not gene or c.size != len(cells) or t.size != len(cells):
                raise ValueError(f"inconsistent labeled and unlabeled row for {accession}: {gene}")
            if np.any(c < 0) or np.any(t < 0):
                raise ValueError(f"negative UMI count for {accession}: {gene}")
            total = c + t
            nonzero = np.flatnonzero(total)
            genes.append(gene)
            indices.append(nonzero.astype(np.int32))
            counts.append(total[nonzero])
            pointers.append(pointers[-1] + nonzero.size)
    if len(set(genes)) != len(genes):
        raise ValueError(f"duplicate gene identifiers for {accession}")
    raw = csr_matrix((np.concatenate(counts), np.concatenate(indices), pointers),
                     shape=(len(genes), len(cells))).T.tocsr()
    library_size = np.asarray(raw.sum(axis=1)).ravel()
    if np.any(library_size <= 0):
        raise ValueError(f"empty cell library for {accession}")
    expression = raw.multiply((10000 / library_size)[:, None]).tocsr()
    expression.data = np.log1p(expression.data)
    return Population(cells, tuple(genes), expression, int(library_size.sum()))


def rank_genes(populations):
    count = sum(len(population.cells) for population in populations)
    sums = sum(np.asarray(p.expression.sum(axis=0)).ravel() for p in populations)
    squares = sum(np.asarray(p.expression.power(2).sum(axis=0)).ravel() for p in populations)
    genes = populations[0].genes
    variance = squares / count - (sums / count) ** 2
    selected = np.lexsort((np.asarray(genes), -variance))[:GENE_COUNT]
    if len(selected) != GENE_COUNT or np.any(variance[selected] <= 0):
        raise ValueError("insufficient variable genes in the training partition")
    return selected


def sample(population, genes, n, seed):
    ids = np.sort(np.random.default_rng(seed).choice(len(population.cells), n, replace=False))
    return population.expression[ids][:, genes].toarray().astype(np.float32), [population.cells[i] for i in ids]


def write_array(path, **data):
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, **data)
    temporary.replace(path)


def file_sha256(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def checked_archive(manifest):
    source = json.loads(manifest.read_text(encoding="utf-8"))
    if source["source_id"] != "O02" or source["acquisition_status"] != "acquired" or len(source["files"]) != 1:
        raise ValueError("expected a verified O02 archive manifest")
    record = source["files"][0]
    path = Path(record["path"])
    if path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
        raise ValueError("O02 archive differs from the acquisition checksum")
    return path, record


def write_adapter_manifests(acquisition, output, record):
    run_spec = output / "run-spec.json"
    frozen = json.loads(run_spec.read_text(encoding="utf-8"))
    if (frozen["source"], frozen["variant"], frozen["archive_sha256"]) != ("O02", VARIANT, record["sha256"]):
        raise ValueError("O02 prepared files differ from the pinned source")
    for minute in FOLDS:
        filenames = [f"fold-{minute}.{role}.npz" for role in ("fit", "truth")]
        write_json(output / f"dataset-fold-{minute}.json", {"acquisition_manifest": str(acquisition.resolve()),
                   "run_spec_sha256": file_sha256(run_spec), "target_minute": minute,
                   "matrices": {name: file_sha256(output / name) for name in filenames}}, freeze=True)


class O02Adapter:
    @staticmethod
    @lru_cache(maxsize=2)
    def fold(manifest):
        descriptor = json.loads(manifest.read_text(encoding="utf-8"))
        target = descriptor["target_minute"]
        run_spec = manifest.parent / "run-spec.json"
        if file_sha256(run_spec) != descriptor["run_spec_sha256"]:
            raise ValueError("O02 time split differs from the frozen description")
        spec = json.loads(run_spec.read_text(encoding="utf-8"))
        path, raw = checked_archive(Path(descriptor["acquisition_manifest"]))
        if (spec["source"], spec["variant"], spec["archive_sha256"]) != ("O02", VARIANT, raw["sha256"]):
            raise ValueError("O02 processed samples differ from the authorized source")
        selection = spec["folds"][str(target)]
        if (tuple(selection["train_minutes"]) != FOLDS[target] or selection["target_minute"] != target
                or not all(minute < target for minute in FOLDS[target])):
            raise ValueError("O02 training snapshots must precede the held-out sample")
        return path, raw, spec, selection, descriptor

    def data_card(self, manifest):
        path, raw, spec, _, _ = self.fold(manifest)
        source = SourceFile(raw["upstream_url"], path, raw["sha256"], "GEO processed supplement")
        counts = SourceCounts(conditions=1, action_programs=1, cells=spec["raw_cells"],
                              samples=len(spec["samples"]), task_instances=len(spec["folds"]))
        return DataCard("O02", "geo:GSE141851", VERSION, CONVERSION, "NCBI GEO public data terms", (source,), counts,
                        "Mus musculus", {MEASUREMENT: "library-normalized log1p UMI abundance"}, "min",
                        ("geo_accession", "minute"), "unpaired cells in observed time-point populations",
                        "Known KCl stimulus at minute zero", "Training-only gene ranking and fixed-seed cell sampling",
                        "Mouse cortical neurons in the KCl time course", "Aligned labeled and unlabeled counts per snapshot",
                        ("A2",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A2", VARIANT):
            raise KeyError((task, variant))
        _, _, _, selection, _ = self.fold(manifest)
        minutes, target = selection["train_minutes"], selection["target_minute"]
        return TaskCard(task, variant, CONVERSION, "population", "held_out_time", "energy_distance",
                        {"distance": "Euclidean", "scored_cells": SCORED_CELLS, "seed": SEED},
                        (MEASUREMENT,), (), ("KCl",), tuple(selection["selected_gene_ids"]), "min",
                        (float(target - minutes[-1]),), (float(minutes[-1] - minutes[0]),), {})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        _, _, _, selection, descriptor = self.fold(manifest)
        minutes, target = tuple(selection["train_minutes"]), selection["target_minute"]
        names = card.target_features

        def load(role, keys, n):
            filename = f"fold-{target}.{role}.npz"
            path = manifest.parent / filename
            if file_sha256(path) != descriptor["matrices"][filename]:
                raise ValueError(f"O02 {role} expression changed after the freeze")
            with np.load(path, allow_pickle=False) as archive:
                matrices = tuple(archive[key] for key in keys)
            if any(m.shape != (n, len(names)) or not np.isfinite(m).all() for m in matrices):
                raise ValueError(f"invalid O02 {role} population coordinates")
            return matrices

        matrices = load("fit", tuple(f"t{minute}" for minute in minutes), FIT_CELLS_PER_TIME)
        history = tuple(ObservationBlock(MEASUREMENT, float(t), float(t), block, names)
                        for t, block in zip(minutes, matrices))
        if partition == "test":
            truth, = load("truth", ("expression",), SCORED_CELLS)
            cases = [(history, target, truth)]
        elif partition == "train":
            cases = [(history[:i], t, matrices[i]) for i, t in enumerate(minutes) if i]
        else:
            raise ValueError(f"invalid O02 partition: {partition}")
        for prefix, t, observed in cases:
            future = (float(t),)
            key = f"O02/{target}/{partition}/{t}min"
            request = build_prediction_request(key, card.target_type, prefix[-1].sampled_at, future, prefix,
                                               (Action("KCl", 0.0, None, 1, 0.0, scheduled_at=0.0),), {},
                                               observation_channels=card.observation_channels,
                                               action_channels=card.action_channels, context_keys=card.context_keys,
                                               target_features=names)
            yield request, ObservedTarget(key, ACCESSIONS[t], card.target_type, future, names, (observed,))


def adapter():
    return O02Adapter()


def prepare(manifest, output):
    path, record = checked_archive(manifest)

    with tarfile.open(path) as archive:
        populations = {minute: read_population(archive, accession, minute) for minute, accession in ACCESSIONS.items()}
    genes = populations[0].genes
    if any(population.genes != genes for population in populations.values()):
        raise ValueError("gene order differs across O02 time points")
    spec = {"source": "O02", "archive_sha256": record["sha256"], "task": "A2", "variant": VARIANT,
            "intervention": "KCl activation of mouse cortical neurons", "time_unit": "minute",
            "measurement": "Labeled plus unlabeled UMI; log1p(10000 * gene count / full cell library size)",
            "samples": {minute: {"geo_accession": ACCESSIONS[minute], "cells": len(population.cells),
                                  "umis": population.counts} for minute, population in populations.items()},
            "raw_genes": len(genes), "raw_cells": sum(len(p.cells) for p in populations.values()),
            "protein_or_cell_type_labels_used": False, "independent_origins": 1,
            "fit_cells_per_time": FIT_CELLS_PER_TIME, "scored_cells": SCORED_CELLS, "metric": "energy_distance",
            "random_seed": SEED, "feature_selection": "Training snapshot cells only, pooled variance with gene-ID tie break",
            "folds": {}}
    arrays = {}
    for target, times in FOLDS.items():
        selected = rank_genes([populations[time] for time in times])
        train, sampled_ids = {}, {}
        for minute in times:
            train[f"t{minute}"], sampled_ids[minute] = sample(populations[minute], selected, FIT_CELLS_PER_TIME,
                                                             SEED + target * 1000 + minute)
        truth, test_ids = sample(populations[target], selected, SCORED_CELLS, SEED + target * 1000 + target)
        arrays[target] = (train, truth)
        spec["folds"][target] = {"train_minutes": times, "target_minute": target,
                                 "unused_minutes": sorted(set(ACCESSIONS) - set(times) - {target}),
                                 "selected_gene_ids": [genes[i] for i in selected], "train_cell_ids": sampled_ids,
                                 "test_cell_ids": test_ids}
    write_json(output / "run-spec.json", spec, freeze=True)
    for target, (train, truth) in arrays.items():
        write_array(output / f"fold-{target}.fit.npz", **train)
        write_array(output / f"fold-{target}.truth.npz", expression=truth)
    write_adapter_manifests(manifest, output, record)
    print(f"O02-A2: {spec['raw_cells']} cells, {spec['raw_genes']} genes, {len(FOLDS)} frozen forecasts", flush=True)


def fit_scnode(train, hours, target_hour, seed):
    from optim import running

    if SCNODE_REVISION not in Path(running.__file__).parts:
        raise ValueError("set PYTHONPATH to the frozen scNODE revision")
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = running.constructscNODEModel(train[0].shape[1], **SCNODE_SETTINGS)
    data = [torch.from_numpy(expression) for expression in train]
    model, losses, *_ = running.scNODETrainWithPreTrain(data, hours, model, **SCNODE_TRAINING)
    positions = np.random.default_rng(seed).choice(len(data[0]), SCORED_CELLS, replace=False)
    initial = data[0][positions]
    with torch.inference_mode():
        times = torch.cat((hours, torch.tensor([target_hour])))
        prediction = running.scNODEPredict(model, initial, times, n_cells=SCORED_CELLS)[:, -1, :]
    return prediction, model.state_dict(), losses


def fit_mioflow(train, hours, target_hour, seed, *, output):
    from anndata import AnnData
    from mioflow import mioflow
    from mioflow.gaga import fit_gaga
    import phate
    from sklearn.decomposition import PCA

    if MIOFLOW_REVISION not in Path(mioflow.__file__).parts:
        raise ValueError("set PYTHONPATH to the frozen MIOFlow revision")
    np.random.seed(seed)
    torch.manual_seed(seed)
    adata = AnnData(np.concatenate(train))
    adata.obs["time_hours"] = np.repeat(hours.numpy(), [len(expression) for expression in train])
    pca = PCA(n_components=PCA_COMPONENTS, svd_solver="full")
    adata.obsm["X_pca"] = pca.fit_transform(adata.X)
    adata.varm["PCs"] = pca.components_.T
    embedding = phate.PHATE(random_state=seed, **PHATE_SETTINGS).fit_transform(adata.obsm["X_pca"])
    gaga = fit_gaga(adata.obsm["X_pca"], embedding, **GAGA_SETTINGS)
    model = mioflow.MIOFlow(adata, gaga_model=gaga, obs_time_key="time_hours", exp_dir=str(output),
                           **MIOFLOW_MODEL, **MIOFLOW_TRAINING)
    # The library internally factorizes labels. Restore physical spacing before fitting the ODE.
    model.dataset = mioflow.TimeSeriesDataset([(matrix, float(hour)) for (matrix, _), hour in
                                               zip(model.dataset.time_series_data, hours)])
    model.fit()
    initial = model.dataset.get_initial_condition()
    positions = np.random.default_rng(seed).choice(len(initial), SCORED_CELLS, replace=False)
    with torch.inference_mode():
        times = torch.cat((hours, torch.tensor([target_hour])))
        extension = mioflow.odeint(model.ode_model, initial[positions], times).numpy()
        model.trajectories = extension[-1:] * model.std_vals + model.mean_vals
        prediction = model.decode_to_gene_space()[0]
    weights = {"ode": model.ode_model.state_dict(), "gaga": gaga.state_dict(),
               "gaga_input_mean": torch.from_numpy(gaga.input_scaler.mean_),
               "gaga_input_scale": torch.from_numpy(gaga.input_scaler.scale_),
               "latent_mean": torch.from_numpy(model.mean_vals), "latent_scale": torch.from_numpy(model.std_vals),
               "pca_components": torch.from_numpy(pca.components_), "pca_mean": torch.from_numpy(pca.mean_)}
    return prediction, weights, model.losses


def population_distance(truth, prediction):
    if prediction.shape != truth.shape or not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("predictions must have the frozen population dimensions and finite values")
    cross = cdist(truth, prediction).mean()
    return max(0.0, float(2 * cross - cdist(truth, truth).mean() - cdist(prediction, prediction).mean()))


def run_native(inputs, output, method, *, source="O02", folds=FOLDS, variant=VARIANT):
    spec = json.loads((inputs / "run-spec.json").read_text(encoding="utf-8"))
    if (spec["source"], spec["task"], spec["variant"]) != (source, "A2", variant):
        raise ValueError(f"expected the frozen {source} population forecast")
    packages = ("numpy", "scipy", "torch", "torchdiffeq")
    if method == "B09":
        revision, model, training, fit = SCNODE_REVISION, SCNODE_SETTINGS, SCNODE_TRAINING, fit_scnode
        packages += ("geomloss",)
    else:
        revision, training, fit = MIOFLOW_REVISION, MIOFLOW_TRAINING, partial(fit_mioflow, output=output)
        model = {**MIOFLOW_MODEL, "pca_components": PCA_COMPONENTS, "phate": PHATE_SETTINGS, "gaga": GAGA_SETTINGS}
        packages += ("torchSDE", "anndata", "scikit-learn", "phate", "POT")
    environment = {"python": platform.python_version(), "device": "cpu", "threads": 1,
                   "packages": {p: metadata.version(p) for p in packages}}
    write_json(output / "runtime-lock.json", environment, freeze=True)
    write_json(output / "fit-spec.json", {"benchmark": spec, "method": method, "upstream_revision": revision,
               "model": model, "training": training, "internal_clock": "hours"}, freeze=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    summary = {}
    for target, times in folds.items():
        if spec["folds"][str(target)]["train_minutes"] != list(times):
            raise ValueError(f"{method} fold differs from the frozen clock")
        with np.load(inputs / f"fold-{target}.fit.npz", allow_pickle=False) as data:
            train = [data[f"t{minute}"] for minute in times]
        hours = torch.tensor(times, dtype=torch.float32) / 60
        seed = SEED + target
        prediction, weights, losses = fit(train, hours, target / 60, seed)
        with np.load(inputs / f"fold-{target}.truth.npz", allow_pickle=False) as data:
            truth = data["expression"]
        mean = np.repeat(np.concatenate(train).mean(0, keepdims=True), SCORED_CELLS, axis=0)
        indices = np.random.default_rng(seed).choice(len(train[-1]), SCORED_CELLS, replace=False)
        scores = {name: population_distance(truth, predicted) for name, predicted in
                  {method: prediction, "mean": mean, "persistence": train[-1][indices]}.items()}
        checkpoint = output / f"{method}.fold-{target}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": weights, "method": method, "seed": seed, "target_minute": target,
                    "prediction_sample": torch.from_numpy(prediction.copy())}, temporary)
        temporary.replace(checkpoint)
        write_json(output / f"{method}.fold-{target}.metrics.json", {"source": source, "target_minute": target,
                   "energy_distance": scores, "scored_cells": len(truth), "training_losses": losses})
        print(method, target, scores, flush=True)
        summary[target] = scores
    write_json(output / "summary.json", {"source": source, "task": "A2", "method": method, "folds": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--scnode-inputs", type=Path)
    mode.add_argument("--mioflow-inputs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.manifest:
            prepare(args.manifest, args.output)
        elif args.scnode_inputs:
            run_native(args.scnode_inputs, args.output, "B09")
        else:
            run_native(args.mioflow_inputs, args.output, "B10")


if __name__ == "__main__":
    main()
