"""Compare S09 B01 fits with training-only winsorization and IQR scaling."""

import argparse
from dataclasses import replace
import fcntl
from pathlib import Path
import platform
from statistics import NormalDist, mean

import numpy as np
import torch

from biowm.bergen_benchmark import RIDGE, write_json
from biowm.evidence import read_document
from biowm.prefix_forecast import fit, score
from biowm.registry import Registry
from biowm.s09_benchmark import S09


TAIL_QUANTILES = (0.001, 0.999)
NEW_FITS = ("standard_scale_winsorized", "iqr_scale_unmodified", "iqr_scale_winsorized")
COHORT_FIELDS = ("scored_windows", "scored_cells", "windows_without_truth")


def winsorize(group, lower, upper):
    return replace(group, values=np.clip(group.values, lower, upper))


def run(manifest, candidate, verification, output):
    adapter = S09()
    spec = read_document(candidate / "run-spec.json")
    receipt = read_document(verification)
    if (receipt["source"], receipt["task"], receipt["method"], receipt["status"]) != (
            "S09", "A1", "B01", "candidate_replay_verified"):
        raise ValueError("Expected the verified S09 B01 candidate")
    files, groups, _ = adapter.load(manifest)
    hashes = {file.local_path.name: file.sha256 for file in files}
    splits = adapter.assignments(groups)
    if (hashes, splits, set(splits)) != (spec["file_sha256"], spec["splits"], set(receipt["folds"])):
        raise ValueError("The S09 data or replicate partitions differ from the verified candidate")

    registry = Registry.load()
    settings = registry.method_runtimes["methods"]["B01"]["settings"]
    if settings != spec["method_settings"] or RIDGE != spec["ridge"]:
        raise ValueError("B01 lags or ridge penalty differ from the verified candidate")
    write_json(output / "run-spec.json", {"source": "S09", "task": "A1", "method": "B01",
               "file_sha256": hashes, "splits": splits, "tail_quantiles": TAIL_QUANTILES, "ridge": RIDGE,
               "settings": settings, "variants": NEW_FITS, "primary_metric": "cell_averaged_raw_ratio_mae",
               "winsorization": "Finite training histories and fitted targets only; test data remain unchanged."},
               freeze=True)
    write_json(output / "runtime-lock.json", {"python": platform.python_version(), "numpy": np.__version__,
               "torch": str(torch.__version__), "threads": torch.get_num_threads(), "device": "cpu"}, freeze=True)
    original_observations = {group.id: group.values[np.isfinite(group.values)] for group in groups}
    by_id = {group.id: group for group in groups}
    gaussian = NormalDist()
    gaussian_iqr = gaussian.inv_cdf(0.75) - gaussian.inv_cdf(0.25)
    folds = {}

    for fold, split in splits.items():
        published = read_document(candidate / f"fold-{fold}.metrics.json")
        if published["fold_nmae"] != receipt["folds"][fold]:
            raise ValueError(f"Fold {fold} does not match the candidate verification")
        train = [by_id[name] for name, partition in sorted(split.items()) if partition == "train"]
        held_out = next(by_id[name] for name, partition in split.items() if partition == "test")
        pool = np.concatenate([original_observations[group.id] for group in train])
        lower, q1, median, q3, upper = map(float, np.quantile(
            pool, [TAIL_QUANTILES[0], 0.25, 0.5, 0.75, TAIL_QUANTILES[1]], overwrite_input=True))
        del pool
        capped = [winsorize(group, lower, upper) for group in train]
        old_center, old_scale = map(np.asarray, (published["train_center"], published["train_scale"]))
        robust_center, robust_scale = np.asarray([median]), np.asarray([(q3 - q1) / gaussian_iqr])
        if not np.isfinite(robust_scale).all() or (robust_scale <= 0).any():
            raise ValueError(f"Fold {fold} does not have a finite positive training IQR")
        cohort = {key: published["acquisition_scores"][held_out.id][key] for key in COHORT_FIELDS}
        errors = {"standard_scale_unmodified": published["fold_nmae"]["B01"] * float(old_scale[0]),
                  "persistence": published["fold_nmae"]["persistence"] * float(old_scale[0])}
        variants = ((capped, old_center, old_scale), (train, robust_center, robust_scale),
                    (capped, robust_center, robust_scale))
        for variant, (fit_groups, center, scale) in zip(NEW_FITS, variants, strict=True):
            model = registry.initialize_trajectory("B01", observations=1, actions=0, outputs=1).eval()
            fit(model, fit_groups, center, scale)
            scored = score(held_out, model, center, scale, frame_minutes=adapter.frame_minutes)
            if any(scored[key] != count for key, count in cohort.items()):
                raise ValueError(f"Fold {fold} {variant} changed the held-out evaluation cohort")
            errors[variant] = scored["methods"]["B01"]["normalized_mae"] * float(scale[0])
            file = output / f"{variant}.fold-{fold}.pt"
            pending = file.with_suffix(".pt.tmp")
            torch.save({"method": "B01", "variant": variant, "fold": int(fold), "state_dict": model.state_dict(),
                        "feature_center": center.tolist(), "feature_scale": scale.tolist()}, pending)
            pending.replace(file)
        row = {"held_out": held_out.id, "cohort": cohort, "winsor_limits": [lower, upper],
               "standard_scale": float(old_scale[0]), "robust_scale": float(robust_scale[0]),
               "raw_ratio_mae": errors}
        folds[fold] = row
        write_json(output / f"fold-{fold}.metrics.json", row)
        print(f"S09 fold {fold} held out {held_out.id}, raw-ratio MAE {errors}", flush=True)
    macro = {name: mean(row["raw_ratio_mae"][name] for row in folds.values()) for name in errors}
    write_json(output / "summary.json", {"folds": folds, "equal_replicate_macro_mae": macro})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.manifest.resolve(), args.candidate.resolve(), args.verification.resolve(), args.output)


if __name__ == "__main__":
    main()
