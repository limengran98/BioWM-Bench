"""File-based evaluation of externally generated forecasts on frozen experimental splits."""

from contextlib import contextmanager
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev
import tempfile

import numpy as np


RELEASE_SPECS = {"S04": "release_s04_v1.json", "S07": "release_s07_v1.json"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def panel_specs():
    panels = read_json(Path(__file__).with_name("external_v1.json"))
    for source, additions in read_json(Path(__file__).with_name("external_v2.json")).items():
        panels.setdefault(source, {}).update(additions)
    return panels


def support():
    from .catalog import PAPER_TASKS, reference_results

    archived = reference_results()["results"]
    panels = panel_specs()
    rows = []
    for letter, (task, title) in PAPER_TASKS.items():
        records = [r for r in archived if r["task"] == task]
        sources = {}
        if letter in ("A", "D"):
            sources.update({source: "archive" for source in RELEASE_SPECS})
        for source, entries in panels.items():
            if task in entries:
                sources[source] = ("manifest" if entries[task].get("preparation") == "trajectory" else
                                   "included" if "panel" in entries[task] else "archive")
        checkout = {}
        if letter in ("B", "E"):
            checkout = {source: "frozen RNA payload" for source in sorted({r["source_id"] for r in records})
                        if source.startswith("O")}
        elif letter == "G":
            checkout = {source: "policy replay" for source in ("S05", "S06", "S07")}
        rows.append(dict(checkout=checkout, paper_task=letter, task=task, title=title, archived_settings=len(records),
                         archived_sources=sorted({r["source_id"] for r in records}), external=sources))
    return rows


def release_spec(source, task=None):
    panels = panel_specs()
    if source in panels:
        entries = panels[source]
        if task is None and len(entries) == 1:
            return next(iter(entries.values()))
        if task not in entries:
            letters = ", ".join(v["paper_task"] for v in entries.values())
            raise ValueError(f"{source}: select --paper-task from {letters}")
        return entries[task]
    if source in RELEASE_SPECS and task not in (None, "A1", "A4"):
        raise ValueError(f"{source}: select --paper-task A or D")
    if source not in RELEASE_SPECS:
        raise ValueError(f"no external scoring bundle for source {source!r}")
    return read_json(Path(__file__).with_name(RELEASE_SPECS[source]))


def sha256(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def new_directory(destination):
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".biowm-") as staging:
        path = Path(staging) / "output"
        path.mkdir()
        yield path
        path.rename(destination)


def checked_bundle(bundle, task=None):
    manifest = read_json(bundle / "manifest.json")
    release = manifest["release"]
    spec = release_spec(release["source_id"], task or release.get("task"))
    if manifest["release"] != spec:
        raise ValueError("bundle does not match the installed benchmark release")
    return manifest, spec


def load_arrays(bundle, manifest, fold, filename):
    relative = f"fold-{fold}/{filename}.npz"
    path = bundle / relative
    if sha256(path) != manifest["files"][relative]:
        raise ValueError(f"bundle checksum mismatch: {relative}")
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def carry_forward(history, center, horizon):
    """Return one raw-scale point per future frame from the latest finite reading."""
    columns = np.arange(history.shape[1])
    last = np.where(np.isfinite(history), columns, -1).max(axis=1)
    value = history[np.arange(len(history)), last]
    return np.repeat(np.where(last >= 0, value, center)[:, None], horizon, axis=1)


def write_baseline(bundle, output, task):
    manifest, spec = checked_bundle(bundle, task)
    if spec.get("preparation") == "trajectory":
        from .external_trajectories import baseline
        return baseline(bundle, manifest, output)
    if "paper_task" in spec:
        from .external_scores import write_panel_baseline
        return write_panel_baseline(bundle, manifest, output)
    task = task or "A4"
    with new_directory(output) as staging:
        for fold in spec["folds"]:
            full = load_arrays(bundle, manifest, fold, "after")
            center = manifest["normalization"][fold]["center"]
            data = {
                "id": full["id"],
                "after": carry_forward(full["history"], center, spec["horizon_frames"]),
            }
            if task == "A4":
                hidden = load_arrays(bundle, manifest, fold, "before")
                require_same_ids(full["id"], hidden["id"])
                data["before"] = carry_forward(hidden["history"], center, spec["horizon_frames"])
            np.savez_compressed(staging / f"fold-{fold}.npz", **data)


def require_same_ids(expected, actual):
    if not np.array_equal(expected, actual):
        raise ValueError("benchmark files disagree on example IDs")


def read_predictions(path, ids, width, views):
    with np.load(path, allow_pickle=False) as data:
        if not set(data.files) <= {"id", "before", "after"}:
            raise ValueError(f"{path.name}: unsupported prediction fields")
        if not {"id", *views} <= set(data.files):
            raise ValueError(f"{path.name}: required arrays: id, {', '.join(views)}")
        keys = data["id"]
        if keys.shape != ids.shape or keys.dtype.kind not in "iu":
            raise ValueError(f"{path.name}: provide one integer ID per benchmark example")
        order = np.argsort(keys)
        if not np.array_equal(keys[order], ids):
            raise ValueError(f"{path.name}: IDs must match the frozen examples exactly once")
        output = {}
        for view in views:
            points = data[view]
            if (points.shape != (len(ids), width) or points.dtype.kind not in "iuf"
                    or not np.isfinite(points).all()):
                raise ValueError(f"{path.name}: {view} must be a finite numeric array shaped ({len(ids)}, {width})")
            output[view] = points[order]
    return output


def trajectory_scores(points, truth, cell, center, scale):
    """Reduce observed frames within window, windows within cell, then cells within date."""
    if not np.isfinite(center) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("training center and positive scale must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        z_truth = ((truth.astype(np.float64) - center) / scale).astype(np.float32)
        z_points = ((points.astype(np.float64) - center) / scale).astype(np.float32)
        error = z_points - z_truth
        squared = np.square(error)
    observed = np.isfinite(truth)
    if not np.isfinite(squared[observed]).all():
        raise ValueError("prediction error is outside the supported numeric range")
    count = observed.sum(axis=1)
    usable = count > 0
    lengths = np.bincount(cell[usable])
    present = lengths > 0
    nmae = np.nansum(np.abs(error[usable]), axis=1) / count[usable]
    nrmse = np.sqrt(np.nansum(squared[usable], axis=1) / count[usable])
    result = {}
    for metric, values in (("nmae", nmae), ("nrmse", nrmse)):
        totals = np.bincount(cell[usable], weights=values, minlength=len(lengths))
        result[metric] = float(np.mean(totals[present] / lengths[present]))
    return {**result, "scored_windows": int(usable.sum()), "scored_cells": int(present.sum()),
            "windows_without_truth": int((~usable).sum())}


def evaluate(bundle, predictions, *, task, model, track, external_data):
    manifest, spec = checked_bundle(bundle, task)
    if spec.get("preparation") == "trajectory":
        from .external_trajectories import evaluate as score_trajectory
        return score_trajectory(bundle, manifest, predictions, model, track, external_data)
    if "paper_task" in spec:
        from .external_scores import evaluate_panel
        return evaluate_panel(bundle, manifest, predictions, model, track, external_data)
    task = task or "A4"
    views = ("after",) if task == "A1" else ("before", "after")
    width = spec["horizon_frames"]
    fold_scores = []
    prediction_hashes = {}
    for fold, membership in spec["folds"].items():
        labels = load_arrays(bundle, manifest, fold, "labels")
        path = predictions / f"fold-{fold}.npz"
        submitted = read_predictions(path, labels["id"], width, views)
        prediction_hashes[fold] = sha256(path)
        normal = manifest["normalization"][fold]
        center, scale = normal["center"], normal["scale"]
        row = {"fold": int(fold), "test_acquisition": membership["test"]}
        for view in views:
            inputs = load_arrays(bundle, manifest, fold, view)
            require_same_ids(labels["id"], inputs["id"])
            points = submitted[view]
            baseline = carry_forward(inputs["history"], center, width)
            scores, reference = (trajectory_scores(values, labels["target"], labels["cell"], center, scale)
                                 for values in (points, baseline))
            counts = {name: reference[name] for name in ("scored_windows", "scored_cells", "windows_without_truth")}
            if (counts["scored_windows"], counts["scored_cells"], counts["windows_without_truth"]) != (
                membership["scored_windows"], membership["scored_cells"], membership.get("windows_without_truth", 0)
            ) or not isclose(reference["nmae"], membership[f"persistence_{view}"], abs_tol=1e-8, rel_tol=0):
                raise ValueError(f"fold {fold} {view}: reference scores differ from the frozen report")
            row.update(counts)
            row.update({f"model_{view}_nmae": scores["nmae"], f"model_{view}_nrmse": scores["nrmse"],
                        f"persistence_{view}_nmae": reference["nmae"], f"persistence_{view}_nrmse": reference["nrmse"]})
        row["advantage_after_nmae"] = row["persistence_after_nmae"] - row["model_after_nmae"]
        if task == "A4":
            for name in ("model", "persistence"):
                row[f"{name}_gain_nmae"] = row[f"{name}_before_nmae"] - row[f"{name}_after_nmae"]
            row["extra_gain_nmae"] = row["model_gain_nmae"] - row["persistence_gain_nmae"]
        fold_scores.append(row)
    summary = {}
    for key in fold_scores[0]:
        if key.endswith(("_nmae", "_nrmse")):
            values = [row[key] for row in fold_scores]
            summary[key] = {"mean": mean(values), "sample_sd": stdev(values)}
    return {"release_id": spec["release_id"], "task": task, "model": model, "track": track,
            "paper_task": "A" if task == "A1" else "D", "source_id": spec["source_id"],
            "external_data": external_data, "scored_acquisitions": len(fold_scores),
            "bundle_manifest_sha256": sha256(bundle / "manifest.json"), "predictions_sha256": prediction_hashes,
            "folds": fold_scores, "summary": summary}


def run_command(args):
    if args.benchmark_command == "support":
        rows = support()
        if args.json:
            print(json.dumps(rows, indent=2))
            return
        print("Task   Key   Archived settings   Main CLI inputs")
        for row in rows:
            sources = ", ".join(f"{k} ({v})" for k, v in row["external"].items())
            print(f"{row['paper_task']:<7}{row['task']:<6}{row['archived_settings']:<20}{sources}")
        print("Additional source-checkout routes (not bundled data):")
        for row in rows:
            if row["checkout"]:
                script = "external_locations" if row["paper_task"] == "G" else "external_populations"
                print(f"{row['paper_task']}  {', '.join(row['checkout'])}  scripts/{script}.py")
        print("Location replay accepts new policies on fixed forecasters. RNA scoring needs frozen data.")
        print("See docs/external-benchmark.md for access, tested folds and submission formats.")
    elif args.benchmark_command == "prepare":
        spec = release_spec(args.source, args.task)
        if spec.get("preparation") == "trajectory" and not args.archive:
            raise ValueError(f"{args.source}: supply --archive with the acquisition manifest or data root")
        if args.included != ("panel" in spec):
            option = "--included" if "panel" in spec else "--archive PATH or --download"
            raise ValueError(f"{args.source}: use {option}")
        try:
            if spec.get("preparation") == "trajectory":
                from .external_trajectories import prepare
                prepare(spec, args.archive, args.output)
            elif "paper_task" in spec:
                from .external_inputs import prepare_panel
                prepare_panel(spec, args.archive, args.output)
            else:
                from .external_prepare import prepare_bundle
                prepare_bundle(args.archive, args.output, args.source)
        except ImportError as error:
            raise ValueError("install the preparation dependencies with pip install '.[prepare]'") from error
        print(args.output)
    elif args.benchmark_command == "baseline":
        write_baseline(args.bundle, args.output, args.task)
        print(args.output)
    else:
        if not args.model.strip():
            raise ValueError("supply a model name and revision")
        if (args.track == "open_pretrained") != bool(args.external_data and args.external_data.strip()):
            raise ValueError("supply --external-data for open_pretrained only")
        result = evaluate(args.bundle, args.predictions, task=args.task, model=args.model,
                          track=args.track, external_data=args.external_data)
        report = json.dumps(result, allow_nan=False, indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(report)
            print(args.output)
        else:
            print(report, end="")
