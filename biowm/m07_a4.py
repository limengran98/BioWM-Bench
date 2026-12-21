"""Score an origin-frame reveal on M07's frozen acquisition-day holdouts."""

import argparse
from dataclasses import replace
import fcntl
from math import isclose, isfinite
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .m07_benchmark import M07
from .prefix_forecast import HISTORY, HORIZON, normalization
from .prefix_models import runtime_lock
from .registry import Registry
from .s02_benchmark import digest
from .s09_h100 import score


VARIANT = "fluorescence_origin_frame_reveal"
CONVERSION = "m07-fluorescence-a4-v1"
METHODS = ("B01", "B02", "B04")
LABELS = (*METHODS, "persistence")
VIEWS = ("frozen", "updated")
LANES = ("primary", "replay")
FOLDS = tuple(map(str, range(1, M07.folds + 1)))


class M07ObservationUpdate(M07):
    def read(self, manifest):
        pointer = read_document(manifest)
        if pointer.get("task") == "A4":
            manifest = Path(pointer["a1_fold"])
            if read_document(manifest)["fold"] != pointer["fold"]:
                raise ValueError("M07 A4 and A1 must use the same acquisition fold")
        return super().read(manifest)

    def data_card(self, manifest):
        card = super().data_card(manifest)
        if read_document(manifest).get("task") != "A4":
            return card
        return replace(card, allowed_tasks=("A4",), conversion_version=CONVERSION,
                       sampling_and_labeling_windows="Reveal the origin reporter frame before scoring the same four future frames.",
                       quality_and_missingness="Archived complete tracks with a paired origin-frame reveal.")

    def task_card(self, manifest, task, variant):
        if task == "A1":
            return super().task_card(manifest, task, variant)
        if (task, variant) != ("A4", VARIANT) or read_document(manifest).get("task") != "A4":
            raise KeyError((task, variant))
        card = super().task_card(manifest, "A1", self.variant)
        return replace(card, task=task, variant=variant, version=CONVERSION, primary_metric="update_gain",
                       metric_options={**card.metric_options, "point_metric": "normalized_mae"},
                       feedback_or_selection={"update_window_minutes": self.frame_minutes,
                                              "paired_views": "paired_examples", "same_scoring_origin": True})

    def paired_examples(self, manifest, partition):
        self.task_card(manifest, "A4", VARIANT)
        for updated, truth in super().examples(manifest, "A1", self.variant, partition):
            frozen = replace(updated, observations=tuple(obs for obs in updated.observations
                                                        if obs.available_at < updated.origin))
            yield frozen, updated, truth

    def examples(self, manifest, task, variant, partition):
        if task == "A1":
            yield from super().examples(manifest, task, variant, partition)
        else:
            self.task_card(manifest, task, variant)
            for _, updated, truth in self.paired_examples(manifest, partition):
                yield updated, truth


def adapter():
    return M07ObservationUpdate()


def a1_run(payload, method, lane):
    suffix = "" if lane == "primary" else "-replay"
    return payload / "runs/M07" / f"a1-{method.lower()}-h100-v1{suffix}"


def weight_name(method, fold):
    return f"{method}.fold-{fold}.pt"


def freeze(payload, root):
    baseline = a1_run(payload, "B01", "primary") / "run-spec.json"
    original = read_document(baseline)
    baseline_hash = digest(baseline)
    checkpoints, fits = {}, {}
    if ((original["source"], original["task"], original["variant"], original["history_frames"],
         original["horizon_frames"], original["visible_action_channels"], set(original["splits"]))
            != ("M07", "A1", M07.variant, HISTORY, HORIZON, [], set(FOLDS))):
        raise ValueError("M07 A4 requires the frozen acquisition-day A1 protocol")
    for method in METHODS:
        first, replay = (a1_run(payload, method, lane) for lane in LANES)
        for name in ("run-spec.json", "runtime-lock.json", "summary.json", *(f"fold-{f}.metrics.json" for f in FOLDS)):
            if (first / name).read_bytes() != (replay / name).read_bytes():
                raise ValueError(f"M07 A1 primary and replay differ in {method}/{name}")
        fits[method] = digest(first / "run-spec.json")
        spec = read_document(first / "run-spec.json")
        keys = ("file_sha256", "splits", "measurements", "frame_minutes", "visible_action_channels", "visible_context_keys")
        if (any(spec[k] != original[k] for k in keys)
                or spec.get("baseline_protocol_sha256", fits[method]) != baseline_hash):
            raise ValueError(f"M07 A1 checkpoint uses a different protocol for {method}")
        checkpoints[method] = {lane: {} for lane in LANES}
        for fold in FOLDS:
            name = weight_name(method, fold)
            if not equal_checkpoint(first / name, replay / name):
                raise ValueError(f"M07 A1 primary and replay weights differ for {name}")
            for lane, location in zip(LANES, (first, replay), strict=True):
                checkpoints[method][lane][fold] = digest(location / name)
    pinned = (Path(__file__), *(Path(__file__).with_name(name) for name in
               ("m07_benchmark.py", "grouped_prefix.py", "prefix_forecast.py", "s09_h100.py", "trajectory_models.py")))
    spec = {"source": "M07", "task": "A4", "variant": VARIANT, "version": M07.version,
            "conversion": CONVERSION, "track": "controlled", "methods": LABELS,
            "history_frames": HISTORY, "horizon_frames": HORIZON, "reveal_minutes": M07.frame_minutes,
            "baseline_protocol_sha256": baseline_hash, "a1_run_spec_sha256": fits, "checkpoint_sha256": checkpoints,
            "splits": original["splits"], "source_code_sha256": {path.name: digest(path) for path in pinned}}
    write_json(root / "run-spec.json", spec, freeze=True)
    return read_document(root / "run-spec.json")


def frozen_predictor(model):
    def predict(window):
        visible = window.observed.clone()
        visible[:, -1] = False
        return model(replace(window, observations=torch.where(visible, window.observations, 0), observed=visible))
    return predict


def frozen_persistence(window):
    previous = window.observations[:, -2:-1]
    return {"point": previous.expand(-1, HORIZON, -1)}


def score_fold(payload, spec, lane, fold, groups, device, registry):
    assignments = spec["splits"][fold]
    train = [grp for grp in groups if assignments[grp.id] == "train"]
    heldout, = (grp for grp in groups if assignments[grp.id] == "test")
    center, scale = normalization(train)
    functions, expected = [], {}
    for method in METHODS:
        run = a1_run(payload, method, lane)
        weights = torch.load(run / weight_name(method, fold), map_location="cpu", weights_only=True)
        if (weights["method"], weights["fold"], weights["feature_center"], weights["feature_scale"]) != (
                method, int(fold), center.tolist(), scale.tolist()):
            raise ValueError(f"M07 A4 checkpoint or training scale differs in {method} fold {fold}")
        model = registry.initialize_trajectory(method, observations=1, actions=0, outputs=1).to(device).eval()
        model.load_state_dict(weights["state_dict"])
        functions.extend((frozen_predictor(model), model))
        measured = read_document(run / f"fold-{fold}.metrics.json")
        expected[method] = measured["fold_nmae"][method]
        if method == "B01":
            expected["persistence"] = measured["fold_nmae"]["persistence"]
    names = tuple(f"{label}.{view}" for label in LABELS for view in VIEWS)
    scored = score(heldout, (*functions, frozen_persistence), center, scale, M07.frame_minutes, device, methods=names)
    values = scored.pop("normalized_mae")
    if ((scored["scored_windows"], scored["scored_cells"], scored["windows_without_truth"]) !=
            (heldout.spec()["prediction_windows"], len(heldout.cell_ids), 0)
            or any(not isfinite(value) for value in values.values())
            or any(not isclose(values[f"{name}.updated"], original, rel_tol=0, abs_tol=1e-12)
                   for name, original in expected.items())):
        raise ValueError(f"M07 A4 revealed forecasts must reproduce the complete A1 cohort and scores in fold {fold}")
    paired = {name: {view: values[f"{name}.{view}"] for view in VIEWS} for name in LABELS}
    for row in paired.values():
        row["update_gain"] = row["frozen"] - row["updated"]
    return {"fold": int(fold), "acquisition": heldout.id, "scores": paired,
            "fold_update_gain": {name: row["update_gain"] for name, row in paired.items()}, **scored}


def run(payload, root, spec, lane, selected):
    dataset = M07()
    manifest = payload / "data/manifests/M07.json"
    _, groups, _ = dataset.load(manifest)
    if dataset.assignments(groups) != spec["splits"]:
        raise ValueError("M07 A4 data differ from the frozen acquisition assignments")
    device, lock = runtime_lock("B04", "cuda")
    for method in METHODS:
        original = read_document(a1_run(payload, method, lane) / "runtime-lock.json")
        if lock != original:
            raise ValueError(f"M07 A4 requires the original verified H100 runtime for {method}")
    destination = root / lane
    destination.mkdir(exist_ok=True)
    write_json(destination / "runtime-lock.json", lock, freeze=True)
    registry = Registry.load()
    for fold in (FOLDS if selected is None else (selected,)):
        filename = destination / f"fold-{fold}.metrics.json"
        if not filename.is_file():
            row = score_fold(payload, spec, lane, fold, groups, device, registry)
            write_json(filename, row, freeze=True)
        print(f"M07 A4 {lane} fold {fold} on {lock['cuda']['device_name']}", flush=True)
    paths = {fold: destination / f"fold-{fold}.metrics.json" for fold in FOLDS}
    if all(path.is_file() for path in paths.values()):
        write_json(destination / "summary.json", {"source": "M07", "task": "A4", "variant": VARIANT,
                   "methods": LABELS, "folds": {fold: read_document(path)["fold_update_gain"]
                                               for fold, path in paths.items()}}, freeze=True)


def verification(root, spec):
    first, replay = (root / lane for lane in LANES)
    names = ("runtime-lock.json", "summary.json", *(f"fold-{f}.metrics.json" for f in FOLDS))
    if any((first / name).read_bytes() != (replay / name).read_bytes() for name in names):
        raise ValueError("M07 A4 H100 independent replay differs")
    lock = read_document(first / "runtime-lock.json")
    scores = {fold: read_document(first / f"fold-{fold}.metrics.json") for fold in FOLDS}
    summary = read_document(first / "summary.json")
    if (lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"] or
            summary["folds"] != {f: r["fold_update_gain"] for f, r in scores.items()}):
        raise ValueError("M07 A4 replay must cover all frozen H100 folds")
    fold_macro = {}
    for name in LABELS:
        rows = [row["scores"][name] for row in scores.values()]
        gains = [row["update_gain"] for row in rows]
        result = {key: mean(row[key] for row in rows) for key in (*VIEWS, "update_gain")}
        result.update(fold_sample_sd=stdev(gains), folds_improved=sum(gain > 0 for gain in gains))
        if name != "persistence":
            result["wins_vs_matched_persistence"] = {
                view: sum(row["scores"][name][view] < row["scores"]["persistence"][view] for row in scores.values())
                for view in VIEWS}
        fold_macro[name] = result
    return {"source": "M07", "task": "A4", "variant": VARIANT, "status": "h100_observation_update_replays_verified",
            "baseline_protocol_sha256": spec["baseline_protocol_sha256"], "run_spec_sha256": digest(root / "run-spec.json"),
            "reveal_minutes": spec["reveal_minutes"], "scored_windows": sum(r["scored_windows"] for r in scores.values()),
            "folds": scores, "fold_macro": fold_macro}


def check_interface(dataset, pointer, expected_acquisition):
    if dataset.task_card(pointer, "A4", VARIANT).primary_metric != "update_gain":
        raise ValueError("M07 A4 task card is missing the update metric")
    for partition in ("train", "test"):
        frozen, updated, target = next(dataset.paired_examples(pointer, partition))
        if (frozen.origin != updated.origin or frozen.targets_at != updated.targets_at
                or frozen.targets_at != target.targets_at or frozen.actions != updated.actions
                or len(updated.observations) != HISTORY or frozen.observations != updated.observations[:-1]
                or updated.observations[-1].sampled_at != updated.origin):
            raise ValueError("M07 A4 interface must change only origin-frame visibility")
        if partition == "test" and target.independent_unit_id != expected_acquisition:
            raise ValueError("M07 A4 example crosses the frozen held-out acquisition")


def publish(payload, root, spec):
    proof = verification(root, spec)
    dataset = adapter()
    output = payload / "runs/M07"
    for lane, suffix in zip(LANES, ("", "-replay"), strict=True):
        destination = output / f"a4-origin-frame-h100-v1{suffix}"
        with TemporaryDirectory(prefix=".m07-a4-formal-", dir=root) as temporary:
            stage = Path(temporary)
            copyfile(root / "run-spec.json", stage / "run-spec.json")
            for name in ("runtime-lock.json", "summary.json", *(f"fold-{f}.metrics.json" for f in FOLDS)):
                copyfile(root / lane / name, stage / name)
            for fold in FOLDS:
                pointer = stage / f"fold-{fold}.json"
                write_json(pointer, {"task": "A4", "fold": int(fold),
                           "a1_fold": str(a1_run(payload, "B01", "primary") / pointer.name)})
                if lane == "primary":
                    check_interface(dataset, pointer, proof["folds"][fold]["acquisition"])
                for method in METHODS:
                    name = weight_name(method, fold)
                    original = a1_run(payload, method, lane) / name
                    if digest(original) != spec["checkpoint_sha256"][method][lane][fold]:
                        raise ValueError(f"M07 A4 checkpoint changed before publication: {name}")
                    copyfile(original, stage / name)
            if not destination.exists():
                stage.rename(destination)
            elif ({p.name for p in stage.iterdir()} != {p.name for p in destination.iterdir()}
                  or any(digest(p) != digest(destination / p.name) for p in stage.iterdir())):
                raise ValueError(f"Published M07 A4 results differ at {destination}")
    write_json(output / "a4-acceptance.json", proof, freeze=True)
    print("Verified and published M07 A4 on all seven H100 acquisition folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=(*LANES, "publish"))
    parser.add_argument("--fold", choices=FOLDS)
    args = parser.parse_args()
    if args.phase == "publish" and args.fold is not None:
        parser.error("Publishing requires every acquisition fold")
    payload = args.payload.resolve()
    root = payload / "pilot-runs/M07/a4-origin-frame-v1"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = freeze(payload, root)
        if args.phase == "publish":
            publish(payload, root, spec)
        else:
            run(payload, root, spec, args.phase, args.fold)


if __name__ == "__main__":
    main()
