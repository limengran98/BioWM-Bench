"""Re-express independently reproduced S09 candidate scores on a train-only IQR scale."""

import argparse
from pathlib import Path
from statistics import NormalDist, mean

import numpy as np

from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.s09_benchmark import S09


def audit(manifest, candidate, verification):
    spec = read_document(candidate / "run-spec.json")
    receipt = read_document(verification)
    if (receipt["source"], receipt["task"], receipt["method"], receipt["status"]) != (
            "S09", "A1", "B01", "candidate_replay_verified"):
        raise ValueError("Expected the verified S09 B01 candidate")
    if set(spec["splits"]) != set(receipt["folds"]) or len(spec["splits"]) != 3:
        raise ValueError("Expected three verified replicate folds")

    adapter = S09()
    files, groups, _ = adapter.load(manifest)
    hashes = {file.local_path.name: file.sha256 for file in files}
    if spec["file_sha256"] != hashes or spec["splits"] != adapter.assignments(groups):
        raise ValueError("The candidate data or split differs from the verified input")
    finite_values = {group.id: group.values[np.isfinite(group.values)] for group in groups}
    normal = NormalDist()
    normal_iqr = normal.inv_cdf(0.75) - normal.inv_cdf(0.25)
    rows = {}
    for fold, split in spec["splits"].items():
        training = sorted(group for group, partition in split.items() if partition == "train")
        held_out = next(group for group, partition in split.items() if partition == "test")
        pool = np.concatenate([finite_values[group] for group in training])
        q1, median, q3 = map(float, np.quantile(pool, [0.25, 0.5, 0.75], overwrite_input=True))
        scale = (q3 - q1) / normal_iqr
        scores = read_document(candidate / f"fold-{fold}.metrics.json")
        recorded = scores["fold_nmae"]
        original_scale, = scores["train_scale"]
        if (recorded != receipt["folds"][fold] or not np.isfinite([original_scale, scale]).all()
                or min(original_scale, scale) <= 0):
            raise ValueError(f"The verified metrics or training scales differ in fold {fold}")
        raw = {method: value * original_scale for method, value in recorded.items()}
        adjusted = {method: value / scale for method, value in raw.items()}
        rows[fold] = {"training_replicates": training, "held_out": held_out, "training_q1": q1,
                      "training_median": median, "training_q3": q3, "training_std": original_scale,
                      "training_iqr_scale": scale, "std_over_iqr_scale": original_scale / scale,
                      "published_nmae": recorded, "raw_ratio_mae": raw, "iqr_scaled_mae": adjusted}
    metrics = ("published_nmae", "raw_ratio_mae", "iqr_scaled_mae")
    macro = {metric: {method: mean(row[metric][method] for row in rows.values())
                      for method in next(iter(rows.values()))[metric]} for metric in metrics}
    return {"source": "S09", "task": "A1", "method": "B01", "status": "scale_sensitivity_verified",
            "analysis": "Same independently reproduced predictions and scoring cohort, converted to EKAR ratio units "
                        "and divided by the pooled observed training-replicate IQR divided by the standard-normal IQR.",
            "source_sha256": hashes, "folds": rows, "equal_replicate_macro_average": macro}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(args.manifest, args.candidate, args.verification))


if __name__ == "__main__":
    main()
