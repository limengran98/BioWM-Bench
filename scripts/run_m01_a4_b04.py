"""Replay the older M01 B04 fit with its native padded convolution."""

import argparse
import fcntl
from pathlib import Path
from types import MethodType

from torch.nn import functional as F

from biowm import a4_missing_methods, m01_a4
from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.prefix_models import load_frozen
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from scripts import run_grouped_a4_followup, run_m01_a4


METHOD = "B04"


def native_convolution(block, hidden):
    residual = hidden
    for layer in block.layers:
        hidden = F.gelu(layer(hidden)[..., :-block.crop])
    return hidden + residual


class NativeConvolutionRegistry(Registry):
    def initialize_trajectory(self, method, **kwargs):
        model = super().initialize_trajectory(method, **kwargs)
        for block in model.layers:
            block.forward = MethodType(native_convolution, block)
        return model


def run(payload):
    runs = payload / "runs/M01"
    baseline = runs / "a1-sfp1-v1"
    root = payload / "pilot-runs/M01/a4-origin-frame-h100-v1"
    reference = root / "persistence"
    proof = runs / "a4-persistence-verification.json"
    reference_plan = read_document(reference / "run-spec.json")
    accepted = read_document(proof)
    if (accepted["status"] != "h100_observation_update_replays_verified"
            or accepted["run_spec_sha256"] != digest(reference / "run-spec.json")):
        raise ValueError("M01 B04 requires the independently verified persistence evidence")
    common = {key: value for key, value in reference_plan.items() if key != "methods"}
    registry = NativeConvolutionRegistry.load()
    _, groups, _, frame = load_frozen(registry, baseline, payload / "data/manifests/M01.json")
    fits, device, runtime, plan = run_m01_a4.fit_plan(METHOD, baseline, reference, proof, common)
    plan["scoring_code_sha256"] = {**plan["scoring_code_sha256"], Path(__file__).name: digest(Path(__file__))}
    plan["convolution"] = "Native padded CUDA Conv1d cropped to the causal output length."
    candidate = root / "B04-native-convolution"
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        candidate.mkdir(exist_ok=True)
        write_json(candidate / "run-spec.json", plan, freeze=True)
        for lane, fit in zip(run_m01_a4.LANES, fits, strict=True):
            output = candidate / lane
            output.mkdir(exist_ok=True)
            write_json(output / "runtime-lock.json", runtime, freeze=True)
            totals = {}
            for fold, split in plan["splits"].items():
                name = f"fold-{fold}.metrics.json"
                expected = fit / run_grouped_a4_followup.metric_name(METHOD, fold)
                comparator = reference / lane / name
                matched = accepted["folds"][fold]
                if (digest(comparator) != plan["reference_fold_sha256"][fold] or read_document(comparator) != matched
                        or digest(expected) != plan["a1_metrics_sha256"][fold]
                        or digest(fit / f"{METHOD}.fold-{fold}.pt") != plan["checkpoint_sha256"][lane][fold]):
                    raise ValueError(f"M01 B04 frozen input evidence changed on fold {fold}")
                metric = output / name
                if not metric.is_file():
                    train = [group for group in groups if split[group.id] == "train"]
                    test = [group for group in groups if split[group.id] == "test"]
                    row = run_grouped_a4_followup.score_fold("M01", METHOD, fold, fit, train, test, matched,
                                                             read_document(expected), frame, device, registry)
                    write_json(metric, row, freeze=True)
                totals[fold] = read_document(metric)["fold_update_gain"]
                print(f"M01 B04 {lane} native convolution fold {fold} on {runtime['cuda']['device_name']}", flush=True)
            write_json(output / "summary.json", {"source": "M01", "task": "A4", "variant": m01_a4.VARIANT,
                       "methods": [METHOD], "folds": totals}, freeze=True)
        a4_missing_methods.publish(payload, candidate, runs, baseline, fits, plan, "M01", METHOD, "a4-origin-frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    run(parser.parse_args().payload.resolve())


if __name__ == "__main__":
    main()
