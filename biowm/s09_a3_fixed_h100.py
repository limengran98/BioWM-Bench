"""Train and independently replay the S09 B07 knot-aligned CDE pilot."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean

import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from .bergen_benchmark import EPOCHS, SEED, STEP_SIZE, write_json
from .evidence import equal_checkpoint, read_document
from .prefix_models import BATCH_SIZE, runtime_lock
from .registry import Registry
from .s02_benchmark import digest
from .s09_a3_knot_cde import MAX_REPORTER_VARIATION, KnotCDEEndpoint
from .s09_b07_checkpoint import fit_b07, save_checkpoint
from .s09_paired_models import BACKBONE_FILES, load_frozen_pairs, prepare_fold, score_endpoints


METHOD = "B07"
FOLDER = "a3-knot-b07-h100-v1"
SUBSTEPS = 1
FOLDS = ("1", "2", "3")


def paths(store):
    pilot = store / "payload/pilot-runs/S09"
    return pilot, pilot / FOLDER, pilot / (FOLDER + "-replay")


def train(model, window, labels, fold, seed, progress, recipe):
    def check_gradient(optimizer, _args, _kwargs):
        gradients = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if not gradients or not torch.stack([gradient.isfinite().all() for gradient in gradients]).all():
            raise ValueError(f"S09 A3 fixed-grid B07 has a nonfinite or missing gradient on fold {fold}")

    hook = register_optimizer_step_pre_hook(check_gradient)
    try:
        fit_b07(model, window, labels, fold, seed, progress, recipe, interval=120)
    finally:
        hook.remove()


def run(store, output):
    device, runtime = runtime_lock(METHOD, "cuda")
    baseline, source, groups = load_frozen_pairs(store)
    registry = Registry.load()
    binding = registry.method_runtimes["methods"][METHOD]
    labels = [column[0] for column in source["marker_columns"]]
    files = (*BACKBONE_FILES, "s09_a3_knot_cde.py", "s09_a3_fixed_h100.py")
    frozen = {**source, "methods": [METHOD], "baseline_protocol_sha256": digest(baseline / "run-spec.json"),
              "method_settings": binding["settings"], "method_revision": binding["revision"],
              "adaptation": "Read the protein endpoints from the final observed CDE state.",
              "solver": {"name": "knot_aligned_rk4", "substeps_per_observation_interval": SUBSTEPS,
                         "reporter": "asinh of the training-normalized signal with prefix variation capped",
                         "max_reporter_variation": MAX_REPORTER_VARIATION,
                         "clock_covariates": "elapsed time and step width divided by observed prefix duration"},
              "training": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": STEP_SIZE, "seed": SEED,
                           "loss": "masked MSE on training-only transformed targets", "gradient_clip_norm": 5.0},
              "source_code_sha256": {name: digest(Path(__file__).with_name(name)) for name in files}}
    write_json(output / "run-spec.json", frozen, freeze=True)
    write_json(output / "runtime-lock.json", runtime, freeze=True)
    recipe = {"run_spec": digest(output / "run-spec.json"), "runtime": digest(output / "runtime-lock.json"),
              "lane": output.name}
    folds = {}
    for fold in FOLDS:
        roles = frozen["splits"][fold]
        metrics = output / f"fold-{fold}.metrics.json"
        weights = output / f"{METHOD}.fold-{fold}.pt"
        progress = output / f".fold-{fold}.{METHOD}.training.pt"
        held_out, = (groups[name] for name, role in roles.items() if role == "test")
        write_json(output / f"fold-{fold}.json", {"fold": int(fold), "held_out": held_out.id}, freeze=True)
        if metrics.is_file() and weights.is_file():
            folds[fold] = read_document(metrics)["fold_nmae"]
            continue
        training = [groups[name] for name, role in roles.items() if role == "train"]
        histories, outcomes, query, truth, normalization = prepare_fold(training, held_out, device)
        seed = SEED + int(fold)
        torch.manual_seed(seed)
        model = KnotCDEEndpoint(registry, len(labels), substeps=SUBSTEPS).to(device)
        if weights.is_file():
            saved = torch.load(weights, map_location="cpu", weights_only=True)
            if (saved["method"], saved["fold"], saved["normalization"], saved["solver"]) != (
                    METHOD, int(fold), normalization, frozen["solver"]):
                raise ValueError(f"S09 A3 fixed-grid B07 weights differ from the recipe on fold {fold}")
            model.load_state_dict(saved["state_dict"])
        else:
            print(f"S09 {METHOD} H100 fold {fold} fitting {len(outcomes):,} paired cells with fixed RK4 on "
                  f"{runtime['cuda']['device_name']}", flush=True)
            train(model, histories, outcomes, fold, seed, progress, recipe)
            save_checkpoint(weights, {"method": METHOD, "fold": int(fold), "normalization": normalization,
                                      "solver": frozen["solver"],
                                      "state_dict": {key: v.detach().cpu() for key, v in model.state_dict().items()}})
        counts = torch.isfinite(truth).sum(dim=0).tolist()
        reference = read_document(baseline / f"fold-{fold}.metrics.json")
        if reference["held_out"] != held_out.id or counts != [reference["markers"][name]["test_pairs"] for name in labels]:
            raise ValueError(f"S09 A3 fixed-grid B07 score differs from the baseline cohort on fold {fold}")
        scores = score_endpoints(model.eval(), query, truth, held_out.wells)
        folds[fold] = {METHOD: mean(scores)}
        write_json(metrics, {"fold": int(fold), "held_out": held_out.id, "fold_nmae": folds[fold],
                             "readout_nmae": dict(zip(labels, scores, strict=True)),
                             "scored_pairs": dict(zip(labels, counts, strict=True))}, freeze=True)
        progress.unlink(missing_ok=True)
        print(f"S09 A3 fixed-grid {METHOD} fold {fold} completed, nMAE {folds[fold][METHOD]:.8f}", flush=True)
    write_json(output / "summary.json", {"source": "S09", "task": "A3", "variant": source["variant"],
                                         "methods": [METHOD], "folds": folds}, freeze=True)


def verify(pilot, primary, replay):
    for name in ("run-spec.json", "runtime-lock.json", "summary.json",
                 *(f"fold-{fold}.{suffix}" for fold in FOLDS for suffix in ("json", "metrics.json"))):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"S09 A3 fixed-grid B07 replay differs in {name}")
    runtime = read_document(primary / "runtime-lock.json")
    summary = read_document(primary / "summary.json")
    if (runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]
            or (summary["source"], summary["task"], summary["methods"], set(summary["folds"])) !=
            ("S09", "A3", [METHOD], set(FOLDS))):
        raise ValueError("S09 A3 fixed-grid B07 requires all three independent H100 folds")
    for fold in FOLDS:
        weights = f"{METHOD}.fold-{fold}.pt"
        if (not equal_checkpoint(primary / weights, replay / weights)
                or read_document(primary / f"fold-{fold}.metrics.json")["fold_nmae"] != summary["folds"][fold]):
            raise ValueError(f"S09 A3 fixed-grid B07 scores or weights differ on fold {fold}")
    spec = read_document(primary / "run-spec.json")
    write_json(pilot / "A3.B07-fixed-h100-verification.json", {
        **summary, "status": "h100_replay_verified", "primary": primary.name, "replay": replay.name,
        "solver": spec["solver"], "run_spec_sha256": digest(primary / "run-spec.json"),
    }, freeze=True)
    print("S09 A3 fixed-grid B07 passed independent H100 replay on three paired folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--output", type=Path)
    choice.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    store = args.store.resolve()
    pilot, primary, replay = paths(store)
    if args.verify:
        verify(pilot, primary, replay)
        return
    output = args.output.resolve()
    if output not in (primary, replay):
        parser.error("Use the dedicated fixed-grid B07 output or replay directory")
    output.mkdir(exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(store, output)


if __name__ == "__main__":
    main()
