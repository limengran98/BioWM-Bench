"""Verify H100 replays of frozen perturbation experiments against their CPU runs."""

import argparse
import hashlib
from math import isfinite
from pathlib import Path

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document, same_json


CUDA_BUILDS = {
    "B11": {"torch": ("2.0.0+cpu", "2.0.0+cu118"), "torchaudio": ("2.0.1+cpu", "2.0.1+cu118")},
    "B12": {},
    "B13": {"torch": ("2.7.1+cpu", "2.7.1+cu118")},
    "B14": {"torch": ("2.6.0+cpu", "2.6.0+cu118"), "torchvision": ("0.21.0+cpu", "0.21.0+cu118"),
            "torch-scatter": ("2.1.2+pt26cpu", "2.1.2+pt26cu118")},
    "B15": {},
}


def match_runtime(cpu, gpu, method):
    environment_keys = ("python", "threads", "upstream_revision", "dynamic_libraries")
    if any(cpu.get(key) != gpu.get(key) for key in environment_keys):
        raise ValueError("the Python, thread, source revision, or dynamic library lock differs")
    cpu_packages = cpu.get("packages", {key: version for key, version in cpu.items() if key not in {"device", "cuda"}})
    gpu_packages = gpu.get("packages", {key: version for key, version in gpu.items() if key not in {"device", "cuda"}})
    expected = dict(cpu_packages)
    for package, (cpu_version, gpu_version) in CUDA_BUILDS[method].items():
        if expected.get(package) != cpu_version:
            raise ValueError(f"unexpected CPU build of {package}")
        expected[package] = gpu_version
    extras = gpu_packages.keys() - expected.keys()
    if method not in ("B12", "B15") and all(name.startswith("nvidia-") or name == "triton" for name in extras):
        gpu_packages = {name: version for name, version in gpu_packages.items() if name not in extras}
    if expected != gpu_packages:
        raise ValueError("the CPU and H100 runs have different software environment locks")


def training_settings(path):
    settings = read_document(path)
    settings.pop("device", None)
    if "parameters" in settings:
        settings["parameters"].pop("device", None)
    return settings


def fingerprints(directory, names):
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}


def scored_populations(cpu, gpu, method, fold):
    if method == "B13":
        if not cpu["donors"] or cpu["donors"].keys() != gpu["donors"].keys():
            raise ValueError(f"State donor populations differ in fold {fold}")
        return [(scores, gpu["donors"][donor]) for donor, scores in cpu["donors"].items()]
    structural_keys = ("fold", "training_cells", "query_arms", "validation_wells", "query_targets", "go_isolated_genes")
    if any(cpu.get(key) != gpu.get(key) for key in structural_keys):
        raise ValueError(f"fold population or graph coverage differs in fold {fold}")
    return [(cpu["scores"], gpu["scores"])]


def match_scores(cpu_scores, gpu_scores, method, fold):
    if cpu_scores["mean"] != gpu_scores["mean"]:
        raise ValueError(f"mean reference differs in fold {fold}")
    points, targets = {"B11": ("budgets", "energy_distance_by_arm"), "B13": ("curve", "query_conditions")}.get(
        method, ("points", "by_target"))
    cpu_points = cpu_scores[method][points]
    gpu_points = gpu_scores[method][points]
    if not cpu_points or [(p["budget"], set(p[targets])) for p in cpu_points] != [
            (p["budget"], set(p[targets])) for p in gpu_points]:
        raise ValueError(f"the scored support budgets or query targets changed in fold {fold}")
    if any(not isfinite(value) for p in [*cpu_points, *gpu_points] for value in p[targets].values()):
        raise ValueError(f"nonfinite target score in fold {fold}")
    if not all(isfinite(scores[method]["budget_auc"]) for scores in (cpu_scores, gpu_scores)):
        raise ValueError(f"nonfinite budget AUC in fold {fold}")
    return len(cpu_points[0][targets])


def compare(cpu, gpu, method):
    if cpu.parent.resolve() != gpu.parent.resolve():
        raise ValueError("the comparison must use the same frozen experiment directory")
    replay = gpu.with_name(gpu.name + "-replay")
    locks = [read_document(directory / "runtime-lock.json") for directory in (cpu, gpu, replay)]
    cpu_lock, gpu_lock, replay_lock = locks
    cpu_device = cpu_lock.get("device")
    if method == "B13" and cpu_device is None and cpu_lock.get("torch", "").endswith("+cpu"):
        cpu_device = "cpu"
    if (cpu_device != "cpu" or gpu_lock["device"] != "cuda" or gpu_lock != replay_lock
            or "H100" not in gpu_lock["cuda"]["device_name"]):
        raise ValueError("CPU and H100 roles or the H100 replay environment differ")
    match_runtime(cpu_lock, gpu_lock, method)
    if training_settings(cpu / "fit-spec.json") != training_settings(gpu / "fit-spec.json"):
        raise ValueError("training settings or input fingerprint changed across devices")
    if not all(same_json(gpu / name, replay / name) for name in ("fit-spec.json", "summary.json")):
        raise ValueError("the independent H100 run did not reproduce the settings and summary")

    cpu_summary = read_document(cpu / "summary.json")
    gpu_summary = read_document(gpu / "summary.json")
    if any(cpu_summary[key] != gpu_summary[key] for key in ("source", "task", "method")) or gpu_summary["method"] != method:
        raise ValueError("the results do not describe the same benchmark binding")
    folds = cpu_summary["folds"]
    if not folds or set(folds) != set(gpu_summary["folds"]):
        raise ValueError("the evaluated fold sets differ")

    comparison = []
    old_metrics = []
    for fold in sorted(folds):
        metric = f"{method}.fold-{fold}.metrics.json"
        weights = f"{method}.fold-{fold}.pt"
        old_metrics.append(metric)
        if not same_json(gpu / metric, replay / metric) or not equal_checkpoint(gpu / weights, replay / weights):
            raise ValueError(f"H100 fold {fold} did not reproduce its metrics and checkpoint")
        populations = scored_populations(read_document(cpu / metric), read_document(gpu / metric), method, fold)
        target_counts = [match_scores(cpu_scores, gpu_scores, method, fold) for cpu_scores, gpu_scores in populations]
        cpu_auc, gpu_auc = folds[fold][method], gpu_summary["folds"][fold][method]
        if not isfinite(cpu_auc) or not isfinite(gpu_auc):
            raise ValueError(f"nonfinite budget AUC in fold {fold}")
        mean_auc = folds[fold]["mean"]
        if mean_auc != gpu_summary["folds"][fold]["mean"]:
            raise ValueError(f"aggregate mean reference differs in fold {fold}")
        comparison.append({"fold": int(fold), "cpu_budget_auc": cpu_auc, "gpu_budget_auc": gpu_auc,
                           "gpu_minus_cpu": gpu_auc - cpu_auc, "mean_reference": mean_auc,
                           "target_count": sum(target_counts)})

    return {"source": gpu_summary["source"], "task": gpu_summary["task"], "method": method,
            "gpu_run": gpu.name, "gpu_replay": replay.name, "cpu_run": cpu.name,
            "matched_software_and_settings": True, "gpu_fold_metrics_and_checkpoints_replayed": True,
            "cpu_fingerprints": fingerprints(cpu, ["runtime-lock.json", "fit-spec.json", "summary.json", *old_metrics]),
            "folds": comparison}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=CUDA_BUILDS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.output, compare(args.cpu, args.gpu, args.method), freeze=True)
