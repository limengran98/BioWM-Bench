"""Local, file-based population and transfer submissions for the frozen RNA panels.

Run from a source checkout. Only the evaluator needs a payload with test labels.
Use the existing --included route for M04. See docs/population-submissions.md.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
from statistics import mean

import numpy as np

BASE = Path(__file__).resolve().parents[1]
FLOW = BASE / "scripts/flow"
PAIRS = BASE / "reports/expanded/new_pairs.csv"
KEYS = ("B_O01", "B_O02", "B_O03", "B_O04", "B_O06",
        "E_O03", "E_O04", "E_O07known", "E_O07novel", "E_O08",
        "E_O09known", "E_O09all", "E_O10")


def runtime(payload):
    if not __debug__:
        raise RuntimeError("Archive checks require Python without -O")
    root = Path(payload).resolve() / "runs"
    if not root.is_dir():
        raise ValueError("Expected a frozen BioWM payload containing runs/")
    sys.path.insert(0, str(FLOW / "expanded"))
    import diagnostics as d
    # The original training loaders use the benchmark checkout by default.
    # Only rebase the data root, keeping each loader's digest checks.
    for obj in (d.pilot, d.plates, d.pooled):
        obj.RUN = root
    for obj in (d.guide, d.donors, d.combo):
        obj.DATA = root.joinpath(*obj.DATA.parts[-2:])
    return d


def visible(d, key, k):
    """Materialize model inputs only. Neither query nor support outcomes are returned."""
    out = {"protocol": np.array(key), "fold": np.array(k)}
    if key == "B_O03":
        groups, counts, load, _ = d.guide.data(k)
        x, _ = d.guide.sample(k, groups, counts, load("query_origin"))
        out["groups"] = np.asarray(groups)
        for role in ("fit_origin", "fit_target"):
            train = load(role)
            for i, label in enumerate(groups):
                out[f"{role}_{i}"] = train[label]
    elif key.startswith("B_") or key == "E_O04":
        pairs, x, cov, scale, _ = d.pilot.inputs(key, k)
        out.update(test_covariates=cov, time_scale=np.asarray(scale))
        for i, (start, end, meta) in enumerate(pairs):
            out.update({f"fit_start_{i}": start, f"fit_end_{i}": end, f"fit_covariates_{i}": meta})
    elif key == "E_O10":
        spec, _, load, _ = d.donors.data(k)
        controls = load("test")[:, 0].copy()
        labels = np.asarray(spec["conditions"])
        x = np.repeat(controls[:, None], len(labels), axis=1)
        out.update(fit=load("fit"), conditions=labels)
    elif key in ("E_O09known", "E_O09all"):
        _, _, vehicle, load = d.plates.files(key, k)
        fit, q, s = load("fit", "query_controls", "support_controls")
        x = np.stack([q, s], axis=1)
        out.update(fit=fit, fit_vehicle=vehicle)
    else:
        if key == "E_O08":
            fit, _, panels, _, _ = d.combo.data(k)
            field = "conditions"
        else:
            fit, _, _, panels, _, _ = d.pooled.data(key, k)
            field = "targets"
            out["fit_controls"] = fit["controls"]
        x = np.concatenate([p["controls"] for p in panels])
        out.update(fit=fit["expression"], fit_labels=fit[field],
                   labels=np.concatenate([p[field] for p in panels]),
                   panel_sizes=np.array([len(p["controls"]) for p in panels]))
    return {**out, "controls": x}


def prediction(path, like, key):
    y = np.load(path, allow_pickle=False)
    if not isinstance(y, np.ndarray) or y.shape != like.shape or y.dtype.kind != "f" or not np.isfinite(y).all():
        raise ValueError(f"{path}: require one finite floating array of shape {like.shape}")
    if key == "E_O10" and not np.array_equal(y[:, 0], like[:, 0]):
        raise ValueError("Keep observed PBS controls unchanged")
    return y


def evaluate(d, key, k, path):
    fold = d.make_fold(key, k)
    y = prediction(path, fold.control, key)
    pred = fold.evaluate(y)
    baseline = fold.evaluate(fold.control)
    native = int(key in d.CLIPPED)
    value = float(pred["scores"][native][0])
    ref = float(baseline["scores"][native][0])
    with PAIRS.open(encoding="utf-8-sig", newline="") as f:
        expected, = [float(r["control"]) for r in csv.DictReader(f)
                     if r["key"] == key and int(r["fold"]) == k and r["method"] == "devo"]
    if not np.isclose(ref, expected, atol=2e-7, rtol=2e-6):
        raise ValueError(f"Reference mismatch for {key}, fold {k}: {ref} vs {expected}")
    return dict(key=key, fold=k, score=value, control=ref, archived_control=expected,
                budgets=list(fold.budgets) or [0],
                energy=[r[native][0] for r in pred["curves"]], manifest_sha256=fold.manifest)


def run(args):
    output = args.output
    if args.command == "baseline":
        files = sorted(args.inputs.glob("fold-*.npz"))
        if not files:
            raise ValueError("No visible folds supplied")
        output.mkdir(parents=True, exist_ok=False)
        for path in files:
            with np.load(path, allow_pickle=False) as arr:
                np.save(output / (path.stem + ".npy"), arr["controls"], allow_pickle=False)
        return
    d = runtime(args.payload)
    keys = KEYS if args.command == "validate" else [args.key]
    if args.command == "prepare":
        output.mkdir(parents=True, exist_ok=False)
        for k in d.EXPECTED[args.key]:
            np.savez(output / f"fold-{k}.npz", **visible(d, args.key, k))
        return
    rows = []
    for key in keys:
        if args.command == "score":
            expected = {f"fold-{k}.npy" for k in d.EXPECTED[key]}
            if {p.name for p in args.predictions.glob("*.npy")} != expected:
                raise ValueError(f"Expected exactly {sorted(expected)}")
        for k in d.EXPECTED[key]:
            if args.command == "validate":
                import tempfile
                with tempfile.TemporaryDirectory() as tmp:
                    tmp = Path(tmp)
                    controls = visible(d, key, k)["controls"]
                    np.save(tmp / "control.npy", controls, allow_pickle=False)
                    row = evaluate(d, key, k, tmp / "control.npy")
                    if abs(row["score"] - row["control"]) > 1e-8:
                        raise ValueError(f"Input/score mismatch {key} {k}")
                    print(key, k, row["score"], flush=True)
            else:
                row = evaluate(d, key, k, args.predictions / f"fold-{k}.npy")
            rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        report = dict(folds=rows)
        if args.command == "score":
            report.update(model=args.model, key=args.key, metric="energy" if args.key.startswith("B_") else "budget_mean_energy",
                          score=mean(r["score"] for r in rows), control=mean(r["control"] for r in rows))
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="command", required=True)
    for action in ("prepare", "baseline", "score", "validate"):
        parser = cmd.add_parser(action)
        if action != "baseline":
            parser.add_argument("--payload", type=Path, default=BASE / "persistent/biowm-share/payload")
        if action in ("prepare", "score"):
            parser.add_argument("--key", choices=KEYS, required=True)
        if action == "baseline":
            parser.add_argument("--inputs", type=Path, required=True)
        if action == "score":
            parser.add_argument("--predictions", type=Path, required=True)
            parser.add_argument("--model", required=True)
        parser.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
