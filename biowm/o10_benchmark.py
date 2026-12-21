"""Build and score a controlled State split on the verified Parse PBMC archive."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import struct
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

from .bergen_benchmark import write_json
from .interfaces import (Action, ContextValue, DataCard, ObservationBlock, ObservedTarget, SourceCounts,
                         SourceFile, TaskCard, build_prediction_request)
from .metrics import budget_auc
from .o02_benchmark import write_array


CONTEXT = "CD4 Memory"
CONTROL = "PBS"
CELLS_PER_GROUP = 32
FEATURES = 128
SEED = 20261123
SUPPORT_BUDGETS = (0, 4, 8)
METHOD = "B13"
VARIANT = "controlled_heldout_donor"
SOURCE_VERSION = "Parse-PBMC-20260203"
CONVERSION_VERSION = "o10-controlled-donor-v1"
STATE_REVISION = "9bbfe78a434a55205e4de834e1ea99f85f7a3add"
WIDTH = 64
LAYERS = 2
EPOCHS = 4
BATCH = 16


class StoredMember(io.RawIOBase):
    def __init__(self, source, start, length):
        self.source = source
        self.start = start
        self.length = length
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=os.SEEK_SET):
        from_position = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.length}[whence]
        if from_position + offset < 0:
            raise ValueError("negative ZIP member cursor")
        self.position = from_position + offset
        return self.position

    def tell(self):
        return self.position

    def readinto(self, buffer):
        length = min(len(buffer), max(0, self.length - self.position))
        data = os.pread(self.source.fileno(), length, self.start + self.position)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


@contextmanager
def open_h5ad(archive_path, checked_member):
    import h5py

    with ZipFile(archive_path) as archive, archive_path.open("rb") as source:
        member = archive.getinfo(checked_member["file"])
        if (member.compress_type != ZIP_STORED or member.file_size != checked_member["bytes"]
                or f"{member.CRC:08x}" != checked_member["crc32"]):
            raise ValueError("Parse H5AD member differs from the verified stored ZIP entry")
        source.seek(member.header_offset)
        header = source.read(30)
        if len(header) != 30 or not header.startswith(b"PK\x03\x04"):
            raise ValueError("invalid ZIP local header")
        filename_bytes, extra_bytes = struct.unpack_from("<HH", header, 26)
        begin = member.header_offset + 30 + filename_bytes + extra_bytes
        with StoredMember(source, begin, member.file_size) as view, h5py.File(view, "r") as data:
            yield data


def read_groups(h5):
    labels, values = [], []
    for axis in ("donor", "cytokine", "cell_type"):
        group = h5[f"obs/{axis}"]
        labels.append(tuple(x.decode() for x in group["categories"][:]))
        values.append(group["codes"][:].astype(np.int32))
    donor, cytokine, cell_type = values
    shape = tuple(map(len, labels))
    valid = (donor >= 0) & (cytokine >= 0) & (cell_type >= 0)
    combined = (donor[valid] * shape[1] + cytokine[valid]) * shape[2] + cell_type[valid]
    counts = np.bincount(combined, minlength=int(np.prod(shape))).reshape(shape)
    return labels, values, counts, int((~valid).sum())


def choose_rows(labels, values, counts):
    donors, cytokines, cell_types = labels
    donor, cytokine, cell_type = values
    context = cell_types.index(CONTEXT)
    control = cytokines.index(CONTROL)
    if np.any(counts[:, control, context] < CELLS_PER_GROUP):
        raise ValueError("every held-out donor needs matched PBS controls")
    chosen = [control] + [i for i in range(len(cytokines))
                          if i != control and np.all(counts[:, i, context] >= CELLS_PER_GROUP)]
    context_rows = np.flatnonzero((cell_type == context) & (donor >= 0) & (cytokine >= 0))
    groups = donor[context_rows] * len(cytokines) + cytokine[context_rows]
    order = np.argsort(groups, kind="stable")
    positions = np.cumsum(np.bincount(groups, minlength=len(donors) * len(cytokines)))
    rng = np.random.default_rng(SEED)
    rows = np.empty((len(donors), len(chosen), CELLS_PER_GROUP), dtype=np.int64)
    for d in range(len(donors)):
        for c, perturbation in enumerate(chosen):
            group = d * len(cytokines) + perturbation
            lower = positions[group - 1] if group else 0
            members = context_rows[order[lower:positions[group]]]
            rows[d, c] = np.sort(rng.choice(members, CELLS_PER_GROUP, replace=False))
    return rows, [cytokines[i] for i in chosen]


def sparse_rows(group, selected):
    order = np.argsort(selected)
    selected = selected[order]
    indptr = group["indptr"][:]
    starts, stops = indptr[selected], indptr[selected + 1]
    row_sizes = stops - starts
    if not np.all(row_sizes > 0):
        raise ValueError("selected empty Parse expression rows")
    ptr = np.concatenate(([0], np.cumsum(row_sizes)))
    values = np.empty(ptr[-1], dtype=np.float32)
    indices = np.empty(ptr[-1], dtype=np.int32)
    data, genes = group["data"], group["indices"]
    for i, (start, stop) in enumerate(zip(starts, stops)):
        values[ptr[i]:ptr[i+1]] = data[start:stop]
        indices[ptr[i]:ptr[i+1]] = genes[start:stop]
    if np.any(values < 0):
        raise ValueError("negative expression counts in the selected Parse rows")
    totals = np.add.reduceat(values, ptr[:-1])
    if not np.all(totals > 0):
        raise ValueError("zero-count library in the selected Parse rows")
    values *= np.repeat(np.float32(10000.0) / totals, row_sizes)
    np.log1p(values, out=values)
    matrix = csr_matrix((values, indices, ptr), shape=(len(selected), int(group.attrs["shape"][1])))
    return matrix[np.argsort(order)]


def prepare(manifest, output):
    raw, = json.loads(manifest.read_text())["files"]
    archive = Path(raw["path"])
    audit = json.loads((manifest.parent / "O10.zip-audit.json").read_text())
    if archive.stat().st_size != audit["archive_bytes"] or raw["sha256"] != audit["sha256"]:
        raise ValueError("Parse archive differs from its SHA-256 and CRC verification receipt")
    member, = [entry for entry in audit["files"] if entry["file"].endswith(".h5ad")]
    with open_h5ad(archive, member) as h5:
        labels, values, counts, unannotated = read_groups(h5)
        rows, conditions = choose_rows(labels, values, counts)
        shape = list(map(int, h5["X"].attrs["shape"]))
        all_samples = len(h5["obs/sample/categories"])
        names = np.asarray(h5["var/_index"].asstr()[:])
        print("O10 coverage", shape, "donor groups", len(labels[0]), "benchmark sampling rows", rows.size, flush=True)
        expression = sparse_rows(h5["X"], rows.ravel())
    donors, cytokines, cell_types = labels
    if len(set(names.tolist())) != len(names) or int(counts.sum()) + unannotated != shape[0]:
        raise ValueError("invalid or incomplete Parse axes")
    order = np.random.default_rng(SEED + 1).permutation(np.arange(1, len(conditions)))
    support = order[:SUPPORT_BUDGETS[-1]].tolist()
    query = sorted(set(range(1, len(conditions))) - set(support))
    if not query:
        raise ValueError("insufficient eligible Parse cytokines for a reserved query set")
    folds = []
    for fold_id, test in enumerate(np.array_split(np.arange(len(donors)), 3), start=1):
        train = np.asarray(sorted(set(range(len(donors))) - set(test.tolist())))
        fit_indices = np.arange(rows.size).reshape(rows.shape)[train].ravel()
        fit = expression[fit_indices]
        avg = np.asarray(fit.mean(0)).ravel().astype(np.float64)
        var = np.asarray(fit.power(2).mean(0)).ravel() - avg ** 2
        selected = np.lexsort((names, -var))[:FEATURES]
        features = names[selected].tolist()
        if len(features) != FEATURES or np.any(var[selected] <= 0):
            raise ValueError("insufficient variable training-only expression features")
        matrices = expression[:, selected].toarray().reshape((*rows.shape, FEATURES))
        write_array(output / f"fold-{fold_id}.fit.npz", expression=matrices[train])
        write_array(output / f"fold-{fold_id}.test.npz", expression=matrices[test])
        digest = {role: hashlib.sha256((output / f"fold-{fold_id}.{role}.npz").read_bytes()).hexdigest()
                  for role in ("fit", "test")}
        folds.append({"fold": fold_id, "training_donors": [donors[i] for i in train],
                      "query_donors": [donors[i] for i in test], "features": features, "matrix_sha256": digest})

    spec = {"source": "O10", "task": "B", "variant": VARIANT, "source_sha256": raw["sha256"],
            "raw_matrix_shape": shape, "raw_samples": all_samples, "raw_donor_labels": donors,
            "raw_cytokine_labels": cytokines, "raw_cell_type_labels": cell_types,
            "raw_counts_by_donor_cytokine_celltype": counts.tolist(), "unannotated_cells": unannotated,
            "cell_type": CONTEXT, "conditions": conditions,
            "conditions_below_minimum_depth": sorted(set(cytokines) - set(conditions)),
            "selected_raw_row_indices": rows.tolist(), "cells_per_group": CELLS_PER_GROUP, "seed": SEED,
            "gene_space": "top training-donor variance after log1p(10000 counts per whole cell library)",
            "support_condition_indices": support, "query_condition_indices": query,
            "eligible_support_budgets": SUPPORT_BUDGETS, "folds": folds,
            "visibility": "matched PBS population at zero budget; new measured conditions from the held-out donor at each support round",
            "model_track": "controlled_from_scratch"}
    write_json(output / "run-spec.json", spec, freeze=True)
    write_adapter_manifests(manifest, output)
    print("O10 input freeze completed", len(conditions), "conditions and", len(folds), "folds", flush=True)


def load_matrix(data, fold, role):
    path = data / f"fold-{fold['fold']}.{role}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != fold["matrix_sha256"][role]:
        raise ValueError(f"Parse {role} matrix changed after the freeze")
    with np.load(path, allow_pickle=False) as matrix:
        return matrix["expression"]


def write_adapter_manifests(acquisition, output):
    schema = output / "run-spec.json"
    spec = json.loads(schema.read_text())
    digest = hashlib.sha256(schema.read_bytes()).hexdigest()
    for fold in spec["folds"]:
        f = fold["fold"]
        write_json(output / f"dataset-fold-{f}.json", {"acquisition_manifest": str(acquisition.resolve()),
                   "input_spec_sha256": digest, "fold": f}, freeze=True)


class O10Adapter:
    @staticmethod
    def load_fold(manifest):
        pointer = json.loads(manifest.read_text())
        raw_manifest = Path(pointer["acquisition_manifest"])
        archive_record, = json.loads(raw_manifest.read_text())["files"]
        spec_path = manifest.parent / "run-spec.json"
        if hashlib.sha256(spec_path.read_bytes()).hexdigest() != pointer["input_spec_sha256"]:
            raise ValueError("Parse donor split differs from the frozen spec")
        spec = json.loads(spec_path.read_text())
        audit = json.loads((raw_manifest.parent / "O10.zip-audit.json").read_text())
        path = Path(archive_record["path"])
        match = (spec["source"], spec["variant"], spec["source_sha256"]) == ("O10", VARIANT, audit["sha256"])
        if not match or audit["sha256"] != archive_record["sha256"] or audit["archive_bytes"] != path.stat().st_size:
            raise ValueError("the Parse input differs from the verified archive")
        fold, = [f for f in spec["folds"] if f["fold"] == pointer["fold"]]
        if (set(fold["training_donors"]) & set(fold["query_donors"])
                or set(spec["query_condition_indices"]) & set(spec["support_condition_indices"])):
            raise ValueError("the Parse fold mixes training/query donors or support/query outcomes")
        return path, archive_record, spec, fold

    def data_card(self, manifest):
        path, record, spec, _ = self.load_fold(manifest)
        source = SourceFile(record["upstream_url"], path, record["sha256"], "full Parse ZIP")
        counts = SourceCounts(independent_experiments=len(spec["raw_donor_labels"]), conditions=len(spec["conditions"]),
                              cells=spec["raw_matrix_shape"][0], samples=spec["raw_samples"],
                              task_instances=len(spec["raw_donor_labels"]) * len(spec["query_condition_indices"]))
        return DataCard("O10", "parse:pbmc10m-cytokines", SOURCE_VERSION, CONVERSION_VERSION, "CC BY-NC 4.0",
                        (source,), counts, "Homo sapiens", {"expression": "library-normalized log1p UMI abundance"},
                        "assay_stage", ("donor", "cytokine", "cell_type"), "unpaired endpoint populations",
                        "Matched PBS expression, requested perturbation, and a fixed support order",
                        "Single 24-hour measurement with distinct context and outcome visibility stages",
                        "Held-out CD4 Memory donors with aligned PBS and cytokine groups", "Complete raw cell counts by group",
                        ("B",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("B", VARIANT):
            raise KeyError((task, variant))
        _, _, spec, fold = self.load_fold(manifest)
        return TaskCard(task, variant, CONVERSION_VERSION, "endpoint", "held_out_donor", "budget_auc",
                        {"point_metric": "energy_distance", "aggregation": "cytokine/donor/fold",
                         "support_budgets": tuple(spec["eligible_support_budgets"])},
                        ("PBS_expression",), ("donor", "cell_type"), ("cytokine",), tuple(fold["features"]),
                        "assay_stage", (1.0,), (), {},
                        {"support_conditions": tuple(spec["conditions"][i] for i in spec["support_condition_indices"]),
                         "budget_unit": "measured donor-cytokine group"})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        _, _, spec, fold = self.load_fold(manifest)
        if partition == "train":
            role, donors, conditions = "fit", fold["training_donors"], range(1, len(spec["conditions"]))
        elif partition in {"support", "test"}:
            role, donors = "test", fold["query_donors"]
            conditions = spec[f"{'support' if partition == 'support' else 'query'}_condition_indices"]
        else:
            raise ValueError(f"invalid Parse partition {partition}")
        matrix = load_matrix(manifest.parent, fold, role)
        names = card.target_features
        if matrix.shape != (len(donors), len(spec["conditions"]), CELLS_PER_GROUP, len(names)):
            raise ValueError("wrong donor/condition/expression axes for Parse data")
        for donor, row in zip(donors, matrix):
            for index in conditions:
                cytokine = spec["conditions"][index]
                key = f"O10/{fold['fold']}/{partition}/{donor}/{cytokine}"
                context = {"donor": ContextValue(donor, 0.0), "cell_type": ContextValue(spec["cell_type"], 0.0)}
                request = build_prediction_request(key, card.target_type, 0.0, (1.0,),
                    (ObservationBlock("PBS_expression", 0.0, 0.0, row[0], names),),
                    (Action("cytokine", 0.0, None, cytokine, 0.0, scheduled_at=0.0),), context,
                    observation_channels=card.observation_channels, action_channels=card.action_channels,
                    context_keys=card.context_keys, target_features=names)
                yield request, ObservedTarget(key, donor, card.target_type, (1.0,), names, (row[index],))


def adapter():
    return O10Adapter()


def energy(target, predicted):
    cross = cdist(target, predicted).mean()
    return float(max(0.0, 2.0 * cross - cdist(target, target).mean() - cdist(predicted, predicted).mean()))


def make_state_model(genes, cells, condition_width, device):
    from state.tx.models.state_transition import StateTransitionPerturbationModel

    return StateTransitionPerturbationModel(input_dim=genes, output_dim=genes, hidden_dim=WIDTH,
                pert_dim=condition_width, transformer_backbone_key="llama", transformer_backbone_kwargs={
                    "bidirectional_attention": True, "max_position_embeddings": cells, "hidden_size": WIDTH,
                    "intermediate_size": WIDTH * 2, "num_hidden_layers": LAYERS, "num_attention_heads": 4,
                    "num_key_value_heads": 4, "head_dim": WIDTH // 4, "use_cache": False,
                    "attention_dropout": 0.0, "hidden_dropout": 0.0, "rotary_dim": 0,
                    "use_rotary_embeddings": False}, cell_set_len=cells, predict_residual=True,
                batch_encoder=False, n_encoder_layers=1, n_decoder_layers=1, softplus=True, embed_key="X_hvg").to(device)


def train_state(fit, seed, device="cpu"):
    import torch

    donors, conditions, cells, genes = fit.shape
    torch.manual_seed(seed)
    model = make_state_model(genes, cells, conditions, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0005)
    generator = torch.Generator().manual_seed(seed)
    expression = torch.from_numpy(fit).to(device)
    perturbations = torch.eye(conditions, device=device).unsqueeze(1).expand(-1, cells, -1)
    report = []
    for _ in range(EPOCHS):
        losses = []
        for pairs in torch.randperm(donors * (conditions - 1), generator=generator).split(BATCH):
            pairs = pairs.to(device)
            d, c = pairs // (conditions - 1), pairs % (conditions - 1) + 1
            batch = {"ctrl_cell_emb": expression[d, 0], "pert_emb": perturbations[c], "pert_cell_emb": expression[d, c]}
            predicted = model(batch).reshape(-1, cells, genes)
            loss = model._compute_distribution_loss(predicted, batch["pert_cell_emb"]).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite State distributional training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        report.append(float(np.mean(losses)))
    return model.eval(), perturbations, report


def score_donor(model, perturbations, outcomes, mean, spec):
    import torch

    conditions, cells, genes = outcomes.shape
    support, query = spec["support_condition_indices"], spec["query_condition_indices"]
    baseline = np.broadcast_to(mean, outcomes.shape)
    predicted = np.empty_like(outcomes)
    control_population = torch.from_numpy(outcomes[0]).to(perturbations.device).unsqueeze(0)
    with torch.inference_mode():
        for batch in torch.arange(conditions).split(BATCH):
            controls = control_population.expand(len(batch), -1, -1)
            condition_vectors = perturbations[batch.to(perturbations.device)]
            result = model({"ctrl_cell_emb": controls, "pert_emb": condition_vectors})
            predicted[batch.numpy()] = result.reshape(-1, cells, genes).cpu().numpy()
    metrics = {}
    for method, estimates in ((METHOD, predicted), ("mean", baseline)):
        points = []
        for budget in SUPPORT_BUDGETS:
            observed = support[:budget]
            correction = (outcomes[observed] - estimates[observed]).mean(axis=(0, 1)) if budget else 0.0
            scores = {spec["conditions"][c]: energy(outcomes[c], np.maximum(estimates[c] + correction, 0.0))
                      for c in query}
            points.append({"budget": budget, "score": float(np.mean(list(scores.values()))), "query_conditions": scores})
        metrics[method] = {"budget_auc": budget_auc([(p["budget"], p["score"]) for p in points],
                                                     max_budget=SUPPORT_BUDGETS[-1]), "curve": points}
    return metrics


def run_state(data, output, *, device="cpu"):
    import torch
    import state

    if STATE_REVISION not in Path(state.__file__).parts:
        raise ValueError("use the pinned State source revision in PYTHONPATH")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA-visible device is required for the GPU State run")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    spec_path = data / "run-spec.json"
    spec = json.loads(spec_path.read_text())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    setup = {"native_source_revision": STATE_REVISION, "input_spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
             "epochs": EPOCHS, "batch_size": BATCH, "hidden_dim": WIDTH, "num_layers": LAYERS,
             "optimizer": "AdamW, lr 0.001, weight decay 0.0005", "training_loss": "State energy distribution loss",
             "adaptation": "average signed expression residual over revealed support conditions"}
    runtime = {name: metadata.version(name) for name in ("arc-state", "torch", "numpy", "scipy", "geomloss", "transformers")}
    if device == "cuda":
        runtime.update(device=device, cuda={"torch_cuda": torch.version.cuda, "device_name": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32})
    write_json(output / "fit-spec.json", setup, freeze=True)
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    summaries = {}
    for fold in spec["folds"]:
        f = fold["fold"]
        fitted = load_matrix(data, fold, "fit")
        model, perturbations, report = train_state(fitted, SEED + f, device)
        observed = load_matrix(data, fold, "test")
        mean = fitted[:, 1:].mean(axis=(0, 1, 2))
        donor_results = {donor: score_donor(model, perturbations, values, mean, spec)
                         for donor, values in zip(fold["query_donors"], observed)}
        aggregate = {method: float(np.mean([v[method]["budget_auc"] for v in donor_results.values()]))
                     for method in (METHOD, "mean")}
        checkpoint = output / f"{METHOD}.fold-{f}.pt"
        pending = checkpoint.with_suffix(".pt.tmp")
        torch.save({"state_dict": model.state_dict(), "fit_spec": setup, "fold_spec": fold,
                    "condition_labels": spec["conditions"], "gene_ids": fold["features"]}, pending)
        pending.replace(checkpoint)
        write_json(output / f"{METHOD}.fold-{f}.metrics.json",
                   {"donors": donor_results, "training_loss": report, "mean_budget_auc": aggregate})
        summaries[str(f)] = aggregate
        print(METHOD, "O10 fold", f, "budget_auc", aggregate, flush=True)
    write_json(output / "summary.json", {"source": "O10", "task": "B", "variant": VARIANT, "method": METHOD,
                                         "folds": summaries})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--manifest", type=Path)
    modes.add_argument("--state-inputs", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.manifest is not None:
            prepare(args.manifest, args.output)
        else:
            run_state(args.state_inputs, args.output, device=args.device)


if __name__ == "__main__":
    main()
