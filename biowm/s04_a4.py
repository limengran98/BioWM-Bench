"""Score S04's origin-frame reveal using the independently replayed A1 fits."""

import argparse
from dataclasses import replace
import fcntl
from importlib import metadata
from math import isclose
from pathlib import Path

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import equal_checkpoint, read_document
from .prefix_forecast import HORIZON, normalization, score
from .prefix_models import load_frozen, predict, runtime_lock
from .registry import Registry
from .s02_benchmark import digest
from .s02_observation_update import carry, paired
from .s04_benchmark import S04


VARIANT = "optofgfr_origin_frame_reveal"
CONVERSION = "s04-optofgfr-a4-v1"
METHODS = ("B02", "B03", "B04", "B05", "B06")
LANES = ("primary", "replay")
FOLDS = ("1", "2", "3")
COUNTS = ("scored_windows", "scored_cells", "windows_without_truth")


class ObservationUpdate(S04):
    def read(self, manifest):
        pointer = read_document(manifest)
        if pointer.get("task") == "A4":
            manifest = Path(pointer["a1_fold"])
            if read_document(manifest)["fold"] != pointer["fold"]:
                raise ValueError("S04 reveal requires the corresponding A1 fold")
        return super().read(manifest)

    def data_card(self, manifest):
        card = super().data_card(manifest)
        if read_document(manifest).get("task") == "A4":
            return replace(card, allowed_tasks=("A4",), conversion_version=CONVERSION,
                           sampling_and_labeling_windows="Reveal one origin frame before scoring the same four future frames.")
        return card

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
        for full, truth in super().examples(manifest, "A1", self.variant, partition):
            hidden = replace(full, observations=tuple(obs for obs in full.observations if obs.available_at < full.origin))
            yield hidden, full, truth

    def examples(self, manifest, task, variant, partition):
        if task == "A1":
            yield from super().examples(manifest, task, variant, partition)
        else:
            self.task_card(manifest, task, variant)
            for _, full, truth in self.paired_examples(manifest, partition):
                yield full, truth


def adapter():
    return ObservationUpdate()


def a1_runs(runs, method):
    version = 2 if method == "B04" else 1
    first = runs / f"a1-optofgfr-{method}-h100-v{version}"
    return first, first.with_name(first.name + "-replay")


def verify_a1(first, replay, method, metric_prefix=""):
    files = ("summary.json", "run-spec.json", "runtime-lock.json",
             *(f"{metric_prefix}fold-{fold}.metrics.json" for fold in FOLDS))
    if any((first / file).read_bytes() != (replay / file).read_bytes() for file in files):
        raise ValueError(f"S04 paired A1 records differ for {method}")
    weights = {}
    for fold in FOLDS:
        name = f"{method}.fold-{fold}.pt"
        if not equal_checkpoint(first / name, replay / name):
            raise ValueError(f"S04 paired A1 tensors differ for {method}, fold {fold}")
        weights[fold] = {lane: digest(folder / name) for lane, folder in zip(LANES, (first, replay), strict=True)}
    return weights


def hide_origin(window):
    mask = window.observed.clone()
    mask[:, -1] = False
    return replace(window, observed=mask, observations=torch.where(mask, window.observations, 0))


def score_views(group, model, center, scale, frame, device, label):
    def full(window):
        return predict(model, window, device)

    def hidden(window):
        return predict(model, hide_origin(window), device)

    scores = [score(group, view, center, scale, frame_minutes=frame, method=label) for view in (hidden, full)]
    before, after = scores
    counts = {key: after[key] for key in COUNTS}
    if any(before[key] != value for key, value in counts.items()):
        raise ValueError(f"S04 hidden and revealed cohorts differ in {group.id}")
    return paired(*(view["methods"][label]["normalized_mae"] for view in scores)), after["methods"][label], counts


def require_match(measured, expected, context):
    if any(not isclose(measured[key], expected[key], rel_tol=0, abs_tol=1e-12) for key in measured):
        raise ValueError(f"S04 revealed view differs from the accepted A1 {context}: {measured} vs {expected}")


def fold_result(method, fold, fit, reference, train, test, frame, device, registry, checkpoint_sha):
    center, scale = normalization(train)
    weight = fit / f"{method}.fold-{fold}.pt"
    if digest(weight) != checkpoint_sha:
        raise ValueError(f"S04 {method} checkpoint changed after input verification")
    state = torch.load(weight, map_location="cpu", weights_only=True)
    if (state["method"], state["fold"], state["feature_center"], state["feature_scale"]) != (
            method, int(fold), center.tolist(), scale.tolist()):
        raise ValueError(f"S04 {method} has a mismatched checkpoint on fold {fold}")
    model = registry.initialize_trajectory(method, observations=1, actions=0, outputs=1).to(device).eval()
    model.load_state_dict(state["state_dict"])
    expected_model = read_document(fit / f"{method}.fold-{fold}.metrics.json")["acquisition_scores"][test.id]
    expected_reference = read_document(reference / f"fold-{fold}.metrics.json")["acquisition_scores"][test.id]
    scores, revealed, cohort = score_views(test, model, center, scale, frame, device, method)

    def persistence(window):
        return {"point": carry(window, HORIZON)}

    comparator, revealed_reference, reference_cohort = score_views(test, persistence, center, scale, frame, device, "persistence")
    if cohort != reference_cohort or any(cohort[key] != expected[key] for key in COUNTS
                                       for expected in (expected_model, expected_reference)):
        raise ValueError(f"S04 {method} A4 changed the A1 cohort on fold {fold}")
    require_match(revealed, expected_model["methods"][method], f"{method} fold {fold}")
    require_match(revealed_reference, expected_reference["methods"]["persistence"], f"persistence fold {fold}")
    return {"fold": int(fold), "acquisition": test.id, **cohort,
            "scores": {method: scores, "persistence": comparator},
            "fold_update_gain": {method: scores["update_gain"], "persistence": comparator["update_gain"]}}


def run(payload, methods, selected):
    runs = payload / "runs/S04"
    baseline = runs / "a1-optofgfr-v1"
    verify_a1(baseline, baseline.with_name(baseline.name + "-replay"), "B01")
    registry = Registry.load()
    original, groups, splits, frame = load_frozen(registry, baseline, payload / "data/manifests/S04.json")
    if set(splits) != set(FOLDS):
        raise ValueError("S04 A4 expects the three frozen technical acquisition dates")
    batch = payload / "pilot-runs/S04/a4-origin-frame-h100-v1"
    batch.mkdir(parents=True, exist_ok=True)
    with (batch / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for method in methods:
            first, replay = a1_runs(runs, method)
            weights = verify_a1(first, replay, method, f"{method}.")
            fit = read_document(first / "run-spec.json")
            binding = registry.method_runtimes["methods"][method]
            baseline_hash = digest(baseline / "run-spec.json")
            if (fit["baseline_protocol_sha256"] != baseline_hash or fit["splits"] != splits
                    or (fit["method_settings"], fit["method_revision"]) != (binding["settings"], binding["revision"])):
                raise ValueError(f"S04 {method} differs from the frozen A1 fit")
            device, runtime = runtime_lock(method, "cuda")
            previous = read_document(first / "runtime-lock.json")
            runtime["packages"].update({name: metadata.version(name) for name in previous["packages"].keys() - runtime["packages"].keys()})
            if runtime != previous:
                raise ValueError(f"S04 {method} scoring requires the accepted H100 runtime")
            root = batch / method
            root.mkdir(exist_ok=True)
            paths = ("s04_a4.py", "s04_benchmark.py", "grouped_prefix.py", "prefix_forecast.py",
                     "prefix_models.py", "trajectory_models.py", "s02_observation_update.py")
            write_json(root / "run-spec.json", {"source": "S04", "task": "A4", "variant": VARIANT,
                       "conversion": CONVERSION, "reveal_minutes": frame, "methods": [method], "splits": splits,
                       "history_frames": original["history_frames"], "horizon_frames": original["horizon_frames"],
                       "baseline_protocol_sha256": baseline_hash, "a1_fit_spec_sha256": digest(first / "run-spec.json"),
                       "checkpoint_sha256": weights,
                       "scoring_code_sha256": {name: digest(Path(__file__).with_name(name)) for name in paths}}, freeze=True)
            for lane, fitted in zip(LANES, (first, replay), strict=True):
                output = root / lane
                output.mkdir(exist_ok=True)
                write_json(output / "runtime-lock.json", runtime, freeze=True)
                for fold in (selected,) if selected else FOLDS:
                    path = output / f"fold-{fold}.metrics.json"
                    if not path.is_file():
                        train = [group for group in groups if splits[fold][group.id] == "train"]
                        test, = (group for group in groups if splits[fold][group.id] == "test")
                        result = fold_result(method, fold, fitted, baseline, train, test, frame, device, registry, weights[fold][lane])
                        write_json(path, result, freeze=True)
                    print(f"S04 A4 {method} {lane} fold {fold}: {read_document(path)['scores']}", flush=True)
            verified = []
            for fold in FOLDS:
                a, b = (root / lane / f"fold-{fold}.metrics.json" for lane in LANES)
                if a.is_file() and b.is_file():
                    if a.read_bytes() != b.read_bytes():
                        raise ValueError(f"S04 A4 {method} differs on independently scored fold {fold}")
                    verified.append(fold)
            write_json(root / "replay-check.json", {"source": "S04", "task": "A4", "method": method,
                       "audited_replay_folds": verified, "status": "candidate_replay_verified" if verified == list(FOLDS)
                       else "candidate_replay_incomplete", "run_spec_sha256": digest(root / "run-spec.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--fold", choices=FOLDS)
    args = parser.parse_args()
    run(args.payload.resolve(), tuple(dict.fromkeys(args.method or METHODS)), args.fold)


if __name__ == "__main__":
    main()
