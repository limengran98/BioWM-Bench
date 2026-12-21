"""Small NumPy submissions for B, C, E, F, G and H. Read no test labels."""
import argparse
import json
from pathlib import Path

import numpy as np


def choose_frame(train, inputs):
    # Refit a linear policy on the known schedule. Each training unit has weight one.
    result = np.empty(len(inputs["id"]), dtype=int)
    for channel in np.unique(inputs["channel"]):
        keep = (train["channel"] == channel) & (train["peaks"] > 0)
        n = train["peaks"][keep]
        _, unit = np.unique(train["unit"][keep], return_inverse=True)
        weight = np.sqrt(n / np.bincount(unit, weights=n)[unit])[:, None]
        x = np.column_stack([np.ones(len(n)), train["plan"][keep]])
        y = train["hits"][keep] / n[:, None]
        beta = np.linalg.lstsq(x * weight, y * weight, rcond=None)[0]
        test = inputs["channel"] == channel
        scores = np.column_stack([np.ones(test.sum()), inputs["plan"][test]]) @ beta
        result[test] = 1 + (scores >= scores.max(1, keepdims=True) - 1e-10).argmax(1)
    return result


def predict(task, data, read):
    if task == "B":
        # Carry the mean of the input population forward as a point mass.
        return {"population": np.repeat(data["initial"].mean(1, keepdims=True), 128, axis=1)}
    if task == "C":
        mean = np.nanmean(read("train")["target"], axis=0)
        return {"protein": np.broadcast_to(mean, (len(data["id"]), len(mean)))}
    if task == "E":
        before = data["fit"].copy()
        support = read("reveal-1")
        return {"query_0": before, "query_1": support["support"]}
    if task == "F":
        # Use a common correction across the 16 query groups, including for retention.
        out = {"query_0": data["controls"], "retention_0": data["retention_controls"]}
        residuals = []
        for step in (1, 2):
            feedback = read(f"reveal-{step}")
            residuals.append((feedback["feedback"] - feedback["controls"]).mean((0, 1)))
            offset = np.mean(residuals, 0)
            out[f"query_{step}"] = out["query_0"] + offset
            out[f"retention_{step}"] = out["retention_0"] + offset
        return out
    if task == "G":
        # Precommit to one candidate per group, in descending order of training variance.
        order = np.argsort(-data["fit"].var(axis=1).mean(axis=1))
        ranks = np.zeros((len(order), 2), dtype=int)
        ranks[order, 0] = np.arange(1, len(order) + 1)
        return {"rank": ranks}
    if task == "H":
        return {"frame": choose_frame(read("train"), data)}
    raise ValueError("For tasks A and D use examples/s04_linear.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads((args.bundle / "manifest.json").read_text())["release"]
    args.output.mkdir(parents=True)
    for fold in spec["folds"]:
        def read(name):
            with np.load(args.bundle / f"fold-{fold}" / f"{name}.npz", allow_pickle=False) as file:
                return dict(file)
        data = read("inputs")
        values = predict(spec["paper_task"], data, read)
        np.savez_compressed(args.output / f"fold-{fold}.npz", id=data["id"], **values)


if __name__ == "__main__":
    main()
