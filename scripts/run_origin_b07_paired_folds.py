"""Run prefix B07 A4 scores as independent A1 fold pairs land on CCI."""

from dataclasses import replace
import fcntl
from importlib import metadata
from math import isclose
from os import getpid
from pathlib import Path
from time import sleep

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_models import load_frozen, runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from scripts import run_grouped_a4_followup as grouped
from scripts.cci_a4_fold_scores import active_scoring, save_paired_fold
from scripts.run_origin_a4_b07_h100 import queue_folder
from scripts.run_s06_b07_a4_followup import s02_scoring


METHOD = "B07"
SCORING_ORDER = ("S05", "S01", "S04", "M02")


def preceding_scores(payload, source):
    status = payload / "pilot-runs/S06/a4-frozen-methods-h100-v1/B07/status.json"
    if s02_scoring(payload) or active_scoring(
            status, payload, "scripts.run_s06_b07_a4_followup", {"waiting_for_cci", "scoring"}):
        return True
    return any(active_scoring(queue_folder(payload, predecessor) / "status.json", payload,
                              "scripts.run_origin_a4_b07_h100", {"scoring"})
               for predecessor in SCORING_ORDER[:SCORING_ORDER.index(source)])


def matched_reference(suite, runs, fold, authority, reference_sha, source):
    name = f"fold-{fold}.metrics.json"
    proof = read_document(authority)
    if source == "S04":
        reference = runs / "a4-origin-frame-persistence-h100-v1"
        first = reference / name
        replay_root = reference.with_name(reference.name + "-replay")
        replay = replay_root / name
        reference_plan = read_document(reference / "run-spec.json")
        if (reference_plan["baseline_protocol_sha256"] != proof["baseline_protocol_sha256"]
                or reference_plan["methods"] != ["persistence"]
                or digest(reference / "run-spec.json") != digest(replay_root / "run-spec.json")):
            raise ValueError("S04 persistence reference differs from the accepted A1 protocol")
        accepted = proof["references"][fold]
    else:
        reference = suite / "persistence"
        first, replay = (reference / lane / name for lane in ("primary", "replay"))
        reference_plan = read_document(reference / "run-spec.json")
        if (digest(reference / "run-spec.json") != proof["run_spec_sha256"]
                or (source in {"S01", "S05"} and digest(reference / "verification.json") != reference_sha)):
            raise ValueError(f"{source} persistence run plan or receipt differs")
        accepted = proof["folds"][fold]
    saved = read_document(first)
    ref_hash = digest(first)
    if digest(authority) != reference_sha or saved != accepted or digest(replay) != ref_hash:
        raise ValueError(f"{source} B07 fold {fold} changed the matched persistence evidence")
    return reference, reference_plan, saved, ref_hash


def score_pair(root, baseline, fits, fold, authority, reference_sha, source, native, measure):
    name = f"fold-{fold}.metrics.json"
    metric = f"{METHOD}.{name}"
    weight = f"{METHOD}.fold-{fold}.pt"
    descriptor = f"fold-{fold}.json"
    primary, replay = fits
    if (any(digest(primary / file) != digest(replay / file)
            for file in ("run-spec.json", "runtime-lock.json", metric, descriptor))
            or digest(primary / descriptor) != digest(baseline / descriptor)
            or not equal_checkpoint(primary / weight, replay / weight)):
        raise ValueError(f"{source} B07 A1 independent fold {fold} differs")
    reference, reference_plan, ref, ref_hash = matched_reference(
        root.parent, baseline.parent, fold, authority, reference_sha, source)
    fit_plan = read_document(primary / "run-spec.json")
    baseline_plan = read_document(baseline / "run-spec.json")
    baseline_hash = digest(baseline / "run-spec.json")
    if (fit_plan["baseline_protocol_sha256"] != baseline_hash
            or reference_plan["baseline_protocol_sha256"] != baseline_hash
            or fit_plan["splits"] != baseline_plan["splits"] or reference_plan["splits"] != baseline_plan["splits"]
            or fit_plan["methods"] != [METHOD]
            or fit_plan["frame_minutes"] != baseline_plan["frame_minutes"]
            or reference_plan["reveal_minutes"] != baseline_plan["frame_minutes"]):
        raise ValueError(f"{source} B07 requires the accepted origin-frame protocol")
    by_lane = dict(zip(native.LANES, fits, strict=True))
    checkpoints = {lane: {fold: digest(fit / weight)} for lane, fit in by_lane.items()}
    plan = {**reference_plan, "checkpoint_sha256": checkpoints, "a1_metrics_sha256": {fold: digest(primary / metric)},
            "reference_fold_sha256": {fold: ref_hash}}
    common = {"a1_fit": digest(primary / "run-spec.json"), "a1_runtime": digest(primary / "runtime-lock.json"),
              "a1_metrics": plan["a1_metrics_sha256"][fold], "a1_split": digest(primary / descriptor),
              "a4_receipt": reference_sha, "a4_reference": ref_hash, "a4_scorer": digest(Path(native.__file__))}
    bindings = {lane: {**common, "a1_checkpoint": checkpoints[lane][fold]} for lane in by_lane}
    original = read_document(primary / metric)["fold_nmae"][METHOD]
    reference_scores = ref["scores"] if source == "S04" else ref["scores"]["persistence"]

    def evaluate(lane):
        print(f"{source} A4 {METHOD} {lane} fold {fold} scoring on H100", flush=True)
        return measure(by_lane[lane], lane, fold, reference, {fold: ref}, plan)

    def check(row):
        if (row["scored_windows"] != ref["scored_windows"]
                or row["scores"]["persistence"] != reference_scores
                or not isclose(row["scores"][METHOD]["updated"], original, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"{source} B07 A4 fold {fold} differs from the frozen reference or revealed A1")
        if source == "S04" and (row["acquisition"] != ref["acquisition"]
                                or any(row[key] != ref[key] for key in native.COUNTS)):
            raise ValueError(f"S04 B07 A4 fold {fold} changed the held-out acquisition")

    save_paired_fold(root, fold, bindings, evaluate, check)


def wait_and_score(payload, fits, folds, status, authority, reference_sha, source, native, complete, *, ready_only=False):
    suite = payload / "pilot-runs" / source / "a4-origin-frame-h100-v1"
    root = suite / METHOD
    root.mkdir(parents=True, exist_ok=True)
    baseline = authority.parent / f"{fits[0].name.removesuffix('-B07-h100-v1')}-v1"
    context = None
    completed = set()

    def record(state, fold=None):
        write_json(status, {"pid": getpid(), "status": state, "fold": fold, "completed": sorted(completed)})

    def evaluate(fit, lane, fold, reference, rows, plan):
        nonlocal context
        if context is None:
            pinned = read_document(fits[0] / "runtime-lock.json")
            device, runtime = runtime_lock(METHOD, "cuda")
            runtime["packages"].update({n: metadata.version(n) for n in pinned["packages"].keys() - runtime["packages"].keys()})
            if runtime != pinned:
                raise ValueError(f"{source} B07 A4 requires the original H100 runtime")
            registry = Registry.load()
            _, groups, _, _ = load_frozen(registry, baseline, payload / "data/manifests" / f"{source}.json")
            if source == "S04":
                binding = registry.method_runtimes["methods"][METHOD]
                fit_plan = read_document(fits[0] / "run-spec.json")
                if (fit_plan["method_settings"], fit_plan["method_revision"]) != (binding["settings"], binding["revision"]):
                    raise ValueError("S04 B07 differs from the frozen A1 method")
            if source == "S05":
                groups = [replace(group, id=str(group.id)) for group in groups]
            context = device, registry, groups
        device, registry, groups = context
        split = plan["splits"][fold]
        train = [group for group in groups if split[group.id] == "train"]
        test = [group for group in groups if split[group.id] == "test"]
        if source == "S05":
            return native.score_fit(fit, lane, fold, train, test, reference, rows, plan, device, registry, METHOD)
        if source == "S04":
            acquisition, = test
            return native.fold_result(METHOD, fold, fit, baseline, train, acquisition, plan["reveal_minutes"],
                                      device, registry, plan["checkpoint_sha256"][lane][fold])

        records = "acquisition_scores"
        if source == "S01":
            if len(test) != 48 or {group.replicate for group in test} != {int(fold)}:
                raise ValueError(f"S01 fold {fold} must hold out one entire published replicate")
            records = native.RECORDS
        comparator = rows[fold]
        historical = read_document(fit / f"{METHOD}.fold-{fold}.metrics.json")
        result = grouped.score_fold(source, METHOD, fold, fit, train, test,
                                    {**comparator, "acquisition_scores": comparator[records]},
                                    {"acquisition_scores": historical[records]}, plan["reveal_minutes"], device, registry)
        if source == "S01":
            result[records] = result.pop("acquisition_scores")
        return result

    while True:
        all_ready = complete()
        ready = []
        for fold in sorted(folds):
            existing = any((root / "paired-folds" / f"{fold}.{lane}.json").is_file() for lane in native.LANES)
            required = ("run-spec.json", "runtime-lock.json", f"fold-{fold}.json",
                        f"{METHOD}.fold-{fold}.metrics.json", f"{METHOD}.fold-{fold}.pt")
            if (all_ready and existing) or (not all_ready and fold not in completed and all(
                    (fit / name).is_file() for fit in fits for name in required)):
                ready.append(fold)
        if not ready_only and (ready or all_ready) and preceding_scores(payload, source):
            record("waiting_for_cci", ready[0] if ready else None)
            sleep(30)
            continue
        for fold in ready:
            with (suite / ".lock").open("a") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                record("scoring", fold)
                score_pair(root, baseline, fits, fold, authority, reference_sha, source, native, evaluate)
            completed.add(fold)
            print(f"{source} A4 {METHOD} fold {fold} independently matched on H100", flush=True)
        if all_ready:
            return True
        record("waiting_for_a1")
        if ready_only:
            return False
        sleep(30)
