"""Replay the frozen S02 and S04 observation reveals for missing A4 methods."""

import argparse
import fcntl
from functools import partial
from importlib import metadata
from math import isclose
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import s02_benchmark as s02, s02_observation_update as a02, s04_a4 as a04
from .bergen_benchmark import EPOCHS, SEED, write_json
from .evidence import equal_checkpoint, read_document
from .m07_b08_a4 import advance_training_rng
from .prefix_forecast import HORIZON, normalization, score
from .prefix_models import BATCH_SIZE, load_frozen, predict, runtime_lock, train_data
from .registry import Registry
from .s02_a4_followup import check_comparator
from .s02_models import load_frozen as load_s02


CASES = {"S02-B01": ("S02", "B01", "a1-binary-v1", a02, "a4-observation-update"),
         "S04-B01": ("S04", "B01", "a1-optofgfr-v1", a04, "a4-origin-frame"),
         "S04-B08": ("S04", "B08", "a1-optofgfr-v1", a04, "a4-origin-frame")}
digest = s02.digest
LANES = ("primary", "replay")


def check_original(value, expected):
    if not isclose(value, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(f"Revealed H100 score differs from the accepted A1 value: {value} vs {expected}")
    return abs(value - expected)


def s02_fold(groups, splits, fold, model, center, scale, original, matched, device):
    fields = {}
    max_difference = 0.0
    for field in groups:
        name = field.file_id
        if splits[name] != "test":
            continue
        row = a02.score_field(field, model, center, scale, device)
        expected = original["field_scores"][name]["B01"]
        if any(row[k] != expected[k] for k in ("scored_windows", "scored_timepoints", "valid_cells")):
            raise ValueError(f"S02 B01 full view changed the A1 cohort on {name}")
        max_difference = max(max_difference, check_original(row["scores"]["model"]["updated"], expected["nmae"]))
        fields[name] = row
    scores = {key: a02.paired(*(mean(row["scores"][key][view] for row in fields.values()) for view in ("frozen", "updated")))
              for key in ("model", "persistence")}
    result = {"fold": int(fold), "fields": fields, "scores": scores, "a1_revealed_max_abs_difference": max_difference,
              "fold_update_gain": {"B01": scores["model"]["update_gain"]},
              **{k: sum(row[k] for row in fields.values()) for k in ("scored_windows", "observed_update_windows")}}
    check_comparator(result, matched, "B01", fold)
    return result


def s04_fit_rng(model, train, center, scale, frame, device, seed):
    labels = train_data(train, center, scale, frame, device)[1]
    valid = labels.isfinite().flatten(start_dim=1).any(dim=1)
    count = len(valid)
    if bool(valid.all()):
        advance_training_rng(model, device, count, BATCH_SIZE, EPOCHS)
        return {"training_windows": count, "training_batches": EPOCHS * ((count + BATCH_SIZE - 1) // BATCH_SIZE)}

    generator = torch.Generator(device=device).manual_seed(seed)
    full, tail = divmod(count, BATCH_SIZE)
    full_calls = tail_calls = 0
    for _ in range(EPOCHS):
        shuffled = valid[torch.randperm(count, device=device, generator=generator)]
        full_calls += int(shuffled[:full * BATCH_SIZE].reshape(full, BATCH_SIZE).any(dim=1).sum())
        if tail:
            tail_calls += int(shuffled[full * BATCH_SIZE:].any())
    cuda = torch.cuda.default_generators[device.index]
    offset = cuda.get_offset()
    for size, calls in ((BATCH_SIZE, full_calls), (tail, tail_calls)):
        if calls:
            before = cuda.get_offset()
            torch.randn((size, model.samples, model.recognition.hidden_size), device=device)
            offset += calls * (cuda.get_offset() - before)
    cuda.set_offset(offset)
    np.random.randint(0, 2 ** 31 - 1, size=(full_calls + tail_calls) * HORIZON)
    return {"training_windows": count, "training_batches": full_calls + tail_calls}


def s04_fold(test, fold, method, model, center, scale, original, matched, frame, device):
    def forecast(window):
        return predict(model, window, device)

    def hidden(window):
        return forecast(a04.hide_origin(window))

    score_view = partial(score, test, center=center, scale=scale, frame_minutes=frame, method="model")
    numpy_rng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index]):
            before = score_view(hidden)
    finally:
        np.random.set_state(numpy_rng)
    after = score_view(forecast)
    expected = original["acquisition_scores"][test.id]
    if (matched["acquisition"] != test.id or any(values[key] != matched[key] for key in a04.COUNTS
                                                  for values in (before, after, expected))):
        raise ValueError(f"S04 {method} did not preserve the scoring cohort on {test.id}")
    model_scores = a02.paired(*(row["methods"]["model"]["normalized_mae"] for row in (before, after)))
    difference = check_original(model_scores["updated"], expected["methods"][method]["normalized_mae"])
    scores = {method: model_scores, "persistence": matched["scores"]}
    return {"fold": int(fold), "acquisition": test.id, **{key: after[key] for key in a04.COUNTS}, "scores": scores,
            "a1_revealed_max_abs_difference": difference,
            "fold_update_gain": {name: row["update_gain"] for name, row in scores.items()}}


def run(payload, case, lane):
    source, method, baseline_name, module, output_name = CASES[case]
    runs = payload / "runs" / source
    baseline = runs / baseline_name
    primary, replay = (a04.a1_runs(runs, method) if method == "B08" else
                       (baseline, baseline.with_name(f"{baseline.name}-replay")))
    source_metric = f"{method}." if method == "B08" else ""
    spec = read_document(baseline / "run-spec.json")
    fit_spec = read_document(primary / "run-spec.json")
    fields = spec["splits"]
    proof_file = runs / "a4-acceptance.json"
    proof = read_document(proof_file)
    if (proof["status"] != "h100_observation_update_replays_verified" or
            proof["baseline_protocol_sha256"] != digest(baseline / "run-spec.json")):
        raise ValueError("The accepted A4 references must bind the same A1 split")
    for name in ("run-spec.json", "runtime-lock.json", "summary.json"):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"A1 first and replay runs differ in {name}")
    hashes = {key: {} for key in LANES}
    for fold in fields:
        weight = f"{method}.fold-{fold}.pt"
        metrics = f"{source_metric}fold-{fold}.metrics.json"
        if ((primary / metrics).read_bytes() != (replay / metrics).read_bytes() or
                not equal_checkpoint(primary / weight, replay / weight)):
            raise ValueError(f"A1 replay differs in {case} fold {fold}")
        for phase, folder in zip(LANES, (primary, replay), strict=True):
            hashes[phase][fold] = digest(folder / weight)

    root = payload / "pilot-runs" / source / "a4-additional-h100-v1" / method
    root.mkdir(parents=True, exist_ok=True)
    plan = {"source": source, "task": "A4", "variant": module.VARIANT, "conversion": module.CONVERSION,
            "methods": [method], "splits": fields, "reveal_minutes": a02.REVEAL_MINUTES if source == "S02" else a04.S04.frame_minutes,
            "baseline_protocol_sha256": digest(baseline / "run-spec.json"), "a1_fit_spec_sha256": digest(primary / "run-spec.json"),
            "checkpoint_sha256": hashes, "a1_fitting_device": read_document(primary / "runtime-lock.json")["device"],
            "reference_receipt_sha256": digest(proof_file), "scorer_sha256": digest(Path(__file__)),
            "rng_policy": "Recreate A1 training draw counts and share evaluation draws." if method == "B08" else "Deterministic ARX."}
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(root / "run-spec.json", plan, freeze=True)
        context = (payload, root, runs, baseline, (primary, replay), plan, source, method, output_name)
        if lane == "verify":
            publish(*context)
        else:
            phase_score(context, lane, source_metric, fit_spec, proof)


def phase_score(context, lane, source_metric, fit_spec, proof):
    payload, root, _, baseline, fits, plan, source, method, _ = context
    output = root / lane
    output.mkdir(exist_ok=True)
    fit = fits[LANES.index(lane)]
    device, lock = runtime_lock(method, "cuda")
    reference_lock = read_document(fit / "runtime-lock.json")
    lock["packages"].update({name: metadata.version(name) for name in reference_lock["packages"].keys() - lock["packages"].keys()})
    registry = Registry.load()
    manifest = payload / "data/manifests" / f"{source}.json"
    if source == "S02":
        _, groups = load_s02(baseline, manifest, 4)
    else:
        _, groups, _, frame = load_frozen(registry, baseline, manifest)
    if method == "B08":
        if (lock != reference_lock or fit_spec["baseline_protocol_sha256"] != plan["baseline_protocol_sha256"] or
                fit_spec["splits"] != plan["splits"] or
                tuple(fit_spec["training"][key] for key in ("seed", "batch_size", "epochs")) != (SEED, BATCH_SIZE, EPOCHS)):
            raise ValueError("S04 B08 scoring must follow the frozen H100 fit and random streams")
        for name in ("prefix_models.py", "trajectory_models.py", "bergen_benchmark.py", "prefix_forecast.py", "s04_benchmark.py"):
            if digest(Path(__file__).with_name(name)) != fit_spec["source_code_sha256"][name]:
                raise ValueError(f"S04 B08 A1 scoring dependency differs in {name}")
    write_json(output / "runtime-lock.json", lock, freeze=True)
    totals = {}
    for fold, assignment in plan["splits"].items():
        result = output / f"fold-{fold}.metrics.json"
        if not result.is_file():
            seed = SEED + int(fold)
            torch.manual_seed(seed)
            np.random.seed(seed)
            print(f"{source} A4 {method} {lane} fold {fold}: scoring on {lock['cuda']['device_name']}", flush=True)
            if source == "S02":
                center, scale = s02.fit_scale([field for field in groups if assignment[field.file_id] == "train"])
                matched = read_document(baseline.parent / "a4-observation-update-B03-h100-v1" / f"fold-{fold}.metrics.json")
                reference = proof["methods"]["B03"]["folds"][fold]
                if any(matched[key] != reference[key] for key in ("scores", "scored_windows", "observed_update_windows")):
                    raise ValueError("S02 B03 comparison no longer matches its A4 acceptance")
            else:
                train = [group for group in groups if assignment[group.id] == "train"]
                test, = (group for group in groups if assignment[group.id] == "test")
                center, scale = (value.tolist() for value in normalization(train))
                matched = proof["references"][fold]
            weights = torch.load(fit / f"{method}.fold-{fold}.pt", map_location="cpu", weights_only=True)
            if (weights["method"], weights["fold"], weights["feature_center"], weights["feature_scale"]) != (method, int(fold), center, scale):
                raise ValueError(f"A1 checkpoint does not match {source} fold {fold} normalization")
            model = registry.initialize_trajectory(method, observations=1, actions=int(source == "S02"), outputs=1).to(device).eval()
            model.load_state_dict(weights["state_dict"])
            original = read_document(fit / f"{source_metric}fold-{fold}.metrics.json")
            if source == "S02":
                row = s02_fold(groups, assignment, fold, model, center, scale, original, matched, device)
            else:
                center, scale = np.asarray(center), np.asarray(scale)
                rng = s04_fit_rng(model, train, center, scale, frame, device, seed) if method == "B08" else {}
                row = s04_fold(test, fold, method, model, center, scale, original, matched, frame, device)
                if rng:
                    row["rng"] = rng
            write_json(result, row, freeze=True)
        totals[fold] = read_document(result)["fold_update_gain"]
        print(f"{source} A4 {method} {lane} fold {fold}: nMAE gain {totals[fold][method]:.8f}", flush=True)
    write_json(output / "summary.json", {"source": source, "task": "A4", "variant": plan["variant"],
               "methods": [method], "folds": totals}, freeze=True)


def publish(payload, root, runs, baseline, fits, plan, source, method, output_name):
    primary, replay = (root / lane for lane in LANES)
    for name in ("runtime-lock.json", "summary.json", *(f"fold-{fold}.metrics.json" for fold in plan["splits"])):
        if (primary / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Independent {source} {method} H100 scores differ in {name}")
    runtime = read_document(primary / "runtime-lock.json")
    if runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]:
        raise ValueError("A4 requires independently replayed H100 scores")
    rows = {fold: read_document(primary / f"fold-{fold}.metrics.json") for fold in plan["splits"]}
    for lane, fit in zip(LANES, fits, strict=True):
        name = f"{output_name}-{method}-h100-v1" + ("-replay" if lane == "replay" else "")
        with TemporaryDirectory(prefix=".a4-additional-", dir=runs) as temporary:
            stage = Path(temporary) / "run"
            stage.mkdir()
            copyfile(root / "run-spec.json", stage / "run-spec.json")
            for artifact in ("runtime-lock.json", "summary.json"):
                copyfile(root / lane / artifact, stage / artifact)
            for fold in rows:
                pointer = a02.fold_descriptor(payload, baseline, fold) if source == "S02" else {
                    "task": "A4", "fold": int(fold), "a1_fold": str(baseline / f"fold-{fold}.json")}
                path = stage / f"fold-{fold}.json"
                write_json(path, pointer)
                if source == "S02" and lane == "primary":
                    a02.check_interface(path)
                weight = f"{method}.fold-{fold}.pt"
                if digest(fit / weight) != plan["checkpoint_sha256"][lane][fold]:
                    raise ValueError(f"A1 weights changed in {source} fold {fold}")
                copyfile(fit / weight, stage / weight)
                metric = f"fold-{fold}.metrics.json"
                copyfile(root / lane / metric, stage / metric)
            destination = runs / name
            if not destination.exists():
                stage.rename(destination)
            elif ({p.name for p in destination.iterdir()} != {p.name for p in stage.iterdir()} or
                  any(digest(p) != digest(destination / p.name) for p in stage.iterdir())):
                raise ValueError(f"Existing A4 evidence differs at {destination}")

    deltas = [row["scores"]["persistence"]["updated"] - row["scores"].get(method, row["scores"].get("model"))["updated"]
              for row in rows.values()]
    report = {"source": source, "task": "A4", "method": method, "variant": plan["variant"],
              "status": "h100_observation_update_replays_verified", "a1_fitting_device": plan["a1_fitting_device"],
              "run_spec_sha256": digest(root / "run-spec.json"), "reference_receipt_sha256": plan["reference_receipt_sha256"],
              "runtime": runtime["cuda"]["device_name"], "mean_revealed_persistence_minus_model": mean(deltas),
              "revealed_difference_sample_sd": stdev(deltas), "wins_after_reveal": sum(delta > 0 for delta in deltas),
              "folds": {fold: {key: row[key] for key in ("scores", "scored_windows", "a1_revealed_max_abs_difference")}
                        for fold, row in rows.items()}}
    write_json(runs / f"a4-{method.lower()}-verification.json", report, freeze=True)
    print(f"Verified and indexed {source} A4 {method} on {len(rows)} independently replayed H100 folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--phase", choices=(*LANES, "verify"), required=True)
    args = parser.parse_args()
    run(args.payload.resolve(), args.case, args.phase)


if __name__ == "__main__":
    main()
