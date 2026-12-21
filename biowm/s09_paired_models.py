"""Train the registered sequence backbones on the frozen S09 A3 paired cohort."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn

from .bergen_benchmark import EPOCHS, SEED, STEP_SIZE, write_json
from .evidence import read_document
from .prefix_models import BATCH_SIZE, runtime_lock
from .registry import Registry
from .s02_benchmark import digest
from .s09_b07_checkpoint import fit_b07, save_checkpoint
from .s09_benchmark import MINIMUM_PREFIX_FRAMES, REPLICATES, S09, replicate_evidence
from .s09_h100 import fit_iterative
from .s09_paired import FITTING_QUANTILES, STANDARD_NORMAL_IQR, fit_transform, marker_columns, read_paired
from .trajectory_models import ForecastWindow


METHODS = ("B03", "B05", "B07")
BACKBONE_FILES = ("bergen_benchmark.py", "prefix_models.py", "registry.py", "s09_b07_checkpoint.py",
                  "s09_benchmark.py", "s09_h100.py", "s09_paired.py", "s09_paired_models.py", "trajectory_models.py")


class PairedEndpoint(nn.Module):
    def __init__(self, registry, method, outputs):
        super().__init__()
        self.method = method
        self.backbone = registry.initialize_trajectory(method, observations=1, actions=0, outputs=outputs)

    def forward(self, window):
        packed = window.packed()
        if self.method == "B07":
            import torchcde

            coefficients = torchcde.linear_interpolation_coeffs(packed, t=window.times)
            path = torchcde.LinearInterpolation(coefficients, t=window.times)
            hidden = torchcde.cdeint(X=path, func=self.backbone.field, z0=self.backbone.initial(packed[:, 0]),
                                     t=window.times[[0, -1]], adjoint=False)
        else:
            hidden = self.backbone.input(packed)
            if self.method == "B03":
                hidden, _ = self.backbone.layers(hidden)
            else:
                causal = torch.ones((hidden.shape[1], hidden.shape[1]), device=hidden.device, dtype=torch.bool).triu(1)
                hidden = self.backbone.layers(hidden, mask=causal)
        return {"point": self.backbone.readout(hidden[:, -1])}


def load_frozen_pairs(store):
    payload = store / "payload"
    pilot = payload / "pilot-runs/S09"
    verification = read_document(pilot / "A3.paired-h100-verification.json")
    baseline = pilot / verification["primary"]
    spec_file = baseline / "run-spec.json"
    spec = read_document(spec_file)
    audit = read_document(payload / "data/manifests/S09.A3-source-audit.json")
    if (verification["source"], verification["task"], verification["status"], audit["status"]) != (
            "S09", "A3", "h100_replay_verified", "paired_source_and_split_reverified"):
        raise ValueError("S09 A3 requires the verified paired baseline and source audit")
    if (digest(spec_file) != audit["paired_protocol_sha256"] or spec["history_frames"] != MINIMUM_PREFIX_FRAMES
            or spec["variant"] != audit["variant"]):
        raise ValueError("S09 A3 has a different frozen paired protocol")

    columns = marker_columns(payload / "data/raw/S09/author-materials/Code_files.zip")
    if [list(column) for column in columns] != spec["marker_columns"]:
        raise ValueError("S09 A3 endpoint columns differ from the audited order")
    baseline_coverage = read_document(baseline / "paired-coverage.json")
    groups, digests = {}, {}
    for replicate in REPLICATES:
        source, well_audit = replicate_evidence(store, replicate)
        group, coverage = read_paired(source, well_audit, columns, full_history=True)
        if coverage != baseline_coverage[group.id] or group.features.shape[1] != MINIMUM_PREFIX_FRAMES:
            raise ValueError(f"S09 A3 paired cohort differs for {group.id}")
        groups[group.id] = group
        digests[source.local_path.name] = source.sha256
    if digests != spec["source_sha256"] or S09().assignments(groups.values()) != spec["splits"]:
        raise ValueError("S09 A3 source members or leave-one-replicate-out folds differ")
    return baseline, spec, groups


def endpoint_window(history):
    observations = history.float().unsqueeze(-1)
    return ForecastWindow(observations, torch.ones_like(observations, dtype=torch.bool),
                          observations.new_empty((len(history), history.shape[1], 0)),
                          torch.arange(history.shape[1], dtype=observations.dtype, device=observations.device)
                          * S09.frame_minutes)


def prepare_fold(training, held_out, device):
    def measured(values):
        return torch.as_tensor(values, device=device, dtype=torch.float64)

    train_x = torch.cat([measured(group.features) for group in training])
    train_x, test_x, parameters = fit_transform(train_x, measured(held_out.features))
    train_y = torch.cat([measured(group.targets) for group in training])
    test_y = measured(held_out.targets)
    limits = train_y.new_tensor(FITTING_QUANTILES)
    quantiles = torch.stack([torch.quantile(col[col.isfinite()], limits) for col in train_y.T], dim=1)
    lower, q1, median, q3, upper = quantiles
    scale = (q3 - q1) / STANDARD_NORMAL_IQR
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("S09 A3 requires a finite positive training-only endpoint scale")
    train_y = ((train_y.clamp(lower, upper) - median) / scale).float()
    test_y = (test_y - median) / scale
    normalization = {"history": [value.tolist() for value in parameters],
                     "target": {"median": median.tolist(), "scale": scale.tolist(),
                                "fit_lower": lower.tolist(), "fit_upper": upper.tolist()}}
    return endpoint_window(train_x), train_y, endpoint_window(test_x), test_y, normalization


@torch.inference_mode()
def score_endpoints(model, window, truth, wells):
    points = []
    for observations, mask, actions in zip(window.observations.split(BATCH_SIZE), window.observed.split(BATCH_SIZE),
                                           window.actions.split(BATCH_SIZE), strict=True):
        points.append(model(ForecastWindow(observations, mask, actions, window.times))["point"].double())
    points = torch.cat(points)
    if points.shape != truth.shape or not points.isfinite().all():
        raise ValueError("S09 A3 model must predict every held-out cell and endpoint")
    present = truth.isfinite()
    assignments = torch.eye(97, dtype=truth.dtype, device=truth.device)[torch.as_tensor(wells, device=truth.device)]
    counts = assignments.T @ present.to(truth.dtype)
    totals = assignments.T @ torch.where(present, (points - truth).abs(), 0)
    observed_wells = (counts > 0).sum(dim=0)
    if not observed_wells.all():
        raise ValueError("S09 A3 held-out data are missing a frozen endpoint")
    return ((totals / counts.clamp_min(1)).sum(dim=0) / observed_wells).tolist()


def run(store, output, method):
    device, runtime = runtime_lock(method, "cuda")
    baseline, source_spec, groups = load_frozen_pairs(store)
    registry = Registry.load()
    binding = registry.method_runtimes["methods"][method]
    labels = [column[0] for column in source_spec["marker_columns"]]
    frozen = {**source_spec, "methods": [method], "baseline_protocol_sha256": digest(baseline / "run-spec.json"),
              "method_settings": binding["settings"], "method_revision": binding["revision"],
              "adaptation": "Read all paired endpoints from the final observed backbone state.",
              "training": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": STEP_SIZE, "seed": SEED,
                           "loss": "masked MSE on training-only transformed targets"},
              "source_code_sha256": {name: digest(Path(__file__).with_name(name)) for name in BACKBONE_FILES}}
    write_json(output / "run-spec.json", frozen, freeze=True)
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    recipe = {"run_spec": digest(output / "run-spec.json"), "runtime": digest(output / "runtime-lock.json"),
              "lane": output.name}
    folds = {}
    for fold, roles in frozen["splits"].items():
        metrics_file = output / f"fold-{fold}.metrics.json"
        weights_file = output / f"{method}.fold-{fold}.pt"
        progress = output / f".fold-{fold}.B07.training.pt"
        held_out, = (groups[name] for name, role in roles.items() if role == "test")
        write_json(output / f"fold-{fold}.json", {"fold": int(fold), "held_out": held_out.id}, freeze=True)
        if metrics_file.is_file() and weights_file.is_file():
            folds[fold] = read_document(metrics_file)["fold_nmae"]
            continue
        training = [groups[name] for name, role in roles.items() if role == "train"]
        train_window, train_y, query, truth, normalization = prepare_fold(training, held_out, device)
        seed = SEED + int(fold)
        torch.manual_seed(seed)
        model = PairedEndpoint(registry, method, len(labels)).to(device)
        if weights_file.is_file():
            fitted = torch.load(weights_file, map_location="cpu", weights_only=True)
            if (fitted["method"], fitted["fold"], fitted["normalization"]) != (method, int(fold), normalization):
                raise ValueError(f"S09 A3 fitted weights disagree with fold {fold}")
            model.load_state_dict(fitted["state_dict"])
        else:
            print(f"S09 {method} H100 fold {fold} fitting {len(train_y):,} paired cells on {runtime['cuda']['device_name']}",
                  flush=True)
            if method == "B07":
                fit_b07(model, train_window, train_y, fold, seed, progress, recipe)
            else:
                fit_iterative(model, train_window, train_y, method, fold, seed)
            save_checkpoint(weights_file, {"method": method, "fold": int(fold), "normalization": normalization,
                                          "state_dict": {key: v.detach().cpu() for key, v in model.state_dict().items()}})
        progress.unlink(missing_ok=True)
        counts = torch.isfinite(truth).sum(dim=0).tolist()
        reference = read_document(baseline / f"fold-{fold}.metrics.json")
        if reference["held_out"] != held_out.id or counts != [reference["markers"][name]["test_pairs"] for name in labels]:
            raise ValueError(f"S09 A3 scoring pairs differ from the baseline in fold {fold}")
        scores = score_endpoints(model.eval(), query, truth, held_out.wells)
        folds[fold] = {method: mean(scores)}
        write_json(metrics_file, {"fold": int(fold), "held_out": held_out.id, "fold_nmae": folds[fold],
                                  "readout_nmae": dict(zip(labels, scores, strict=True)),
                                  "scored_pairs": dict(zip(labels, counts, strict=True))})
        print(f"S09 A3 {method} fold {fold} completed, nMAE {folds[fold][method]:.8f}", flush=True)
    write_json(output / "summary.json", {"source": "S09", "task": "A3", "variant": frozen["variant"],
                                         "methods": [method], "folds": folds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args()
    store, output = args.store.resolve(), args.output.resolve()
    allowed = store / "payload/pilot-runs/S09" / f"a3-paired-{args.method.lower()}-h100-v1"
    if output not in (allowed, allowed.with_name(allowed.name + "-replay")):
        parser.error("Use the dedicated paired model output or its replay directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(store, output, args.method)


if __name__ == "__main__":
    main()
