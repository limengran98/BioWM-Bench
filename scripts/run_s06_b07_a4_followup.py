"""Score independently fitted S06 B07 folds ahead of the complete A1 replay."""

import argparse
import fcntl
from importlib import metadata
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


SOURCE = "S06"
METHOD = "B07"


def s02_scoring(payload):
    status = payload / "pilot-runs/S02/a4-b07-followup-h100-v1/status.json"
    return active_scoring(status, payload, "scripts.run_s02_b07_a4_followup", {"scoring"})


def score_pair(root, runs, fits, baseline, fold, measure):
    primary, replay = fits
    name = f"fold-{fold}.metrics.json"
    metric = f"{METHOD}.{name}"
    weight = f"{METHOD}.fold-{fold}.pt"
    descriptor = f"fold-{fold}.json"
    if (any(digest(primary / file) != digest(replay / file)
            for file in ("run-spec.json", "runtime-lock.json", metric, descriptor))
            or digest(primary / descriptor) != digest(baseline / descriptor)
            or not equal_checkpoint(primary / weight, replay / weight)):
        raise ValueError(f"{SOURCE} {METHOD} A1 independent fold {fold} differs")
    reference = runs / "a4-origin-frame-persistence-h100-v1"
    reference_replay = reference.with_name(reference.name + "-replay")
    proof = runs / "a4-b06-acceptance.json"
    accepted = read_document(proof)
    ref = read_document(reference / name)
    a1_plan = read_document(baseline / "run-spec.json")
    fitted = read_document(primary / "run-spec.json")
    a4_plan = read_document(reference / "run-spec.json")
    baseline_hash = digest(baseline / "run-spec.json")
    if (fitted["baseline_protocol_sha256"] != baseline_hash or fitted["splits"] != a1_plan["splits"]
            or fitted["methods"] != [METHOD] or a4_plan["baseline_protocol_sha256"] != baseline_hash
            or a4_plan["splits"] != a1_plan["splits"] or a4_plan["reveal_minutes"] != a1_plan["frame_minutes"]
            or (accepted["source"], accepted["task"], accepted["status"]) != (
                SOURCE, "A4", "h100_observation_update_replays_verified")
            or ref != accepted["folds"][fold] or digest(reference / name) != digest(reference_replay / name)):
        raise ValueError(f"{SOURCE} {METHOD} fold {fold} does not match the accepted A4 reference")
    inputs = {"a1_fit": digest(primary / "run-spec.json"), "a1_runtime": digest(primary / "runtime-lock.json"),
              "a1_metrics": digest(primary / metric), "a1_split": digest(primary / descriptor),
              "a4_receipt": digest(proof), "a4_reference": digest(reference / name),
              "a4_scorer": digest(Path(grouped.__file__))}
    by_lane = dict(zip(grouped.LANES, fits, strict=True))
    bindings = {lane: {**inputs, "a1_checkpoint": digest(fit / weight)} for lane, fit in by_lane.items()}

    def evaluate(lane):
        print(f"{SOURCE} A4 {METHOD} {lane} fold {fold} scoring on H100", flush=True)
        fit = by_lane[lane]
        return measure(fit, fold, a1_plan["splits"][fold], ref, read_document(fit / metric))

    def check(result):
        if (result["scored_windows"] != ref["scored_windows"]
                or result["scores"]["persistence"] != ref["scores"]["persistence"]):
            raise ValueError(f"{SOURCE} A4 fold {fold} changed the matched persistence evidence")

    save_paired_fold(root, fold, bindings, evaluate, check)


def run(payload, *, ready_only=False):
    runs = payload / "runs" / SOURCE
    baseline = runs / "a1-figure3-v1"
    primary = runs / f"a1-figure3-{METHOD}-h100-v1"
    fits = primary, primary.with_name(primary.name + "-replay")
    root = payload / "pilot-runs" / SOURCE / "a4-frozen-methods-h100-v1" / METHOD
    root.mkdir(parents=True, exist_ok=True)
    folds = tuple(read_document(baseline / "run-spec.json")["splits"])
    context = None
    completed = set()

    def fits_complete():
        return all((fit / "summary.json").is_file() for fit in fits)

    def record(state, fold=None):
        write_json(root / "status.json", {"state": state, "pid": getpid(), "fold": fold, "completed": sorted(completed)})

    def measure(fit, fold, split, reference, expected):
        nonlocal context
        if context is None:
            pinned = read_document(primary / "runtime-lock.json")
            device, observed = runtime_lock(METHOD, "cuda")
            observed["packages"].update({name: metadata.version(name)
                                         for name in pinned["packages"].keys() - observed["packages"].keys()})
            if observed != pinned:
                raise ValueError(f"{SOURCE} A4 requires the original {METHOD} H100 runtime")
            registry = Registry.load()
            _, groups, _, frame = load_frozen(registry, baseline, payload / "data/manifests/S06.json")
            context = registry, device, groups, frame
        registry, device, groups, frame = context
        train = [group for group in groups if split[group.id] == "train"]
        test = [group for group in groups if split[group.id] == "test"]
        return grouped.score_fold(SOURCE, METHOD, fold, fit, train, test, reference, expected, frame, device, registry)

    print(f"{SOURCE} A4 {METHOD} will score ready fold pairs when the S02 scoring lane clears", flush=True)
    with (root / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            while not ready_only and s02_scoring(payload):
                record("waiting_for_cci")
                sleep(30)
            if fits_complete():
                break
            for fold in folds:
                if not ready_only and s02_scoring(payload):
                    break
                if fold in completed:
                    continue
                files = (f"fold-{fold}.json", f"{METHOD}.fold-{fold}.metrics.json", f"{METHOD}.fold-{fold}.pt")
                if all((fit / file).is_file() for fit in fits for file in files):
                    record("scoring", fold)
                    score_pair(root, runs, fits, baseline, fold, measure)
                    completed.add(fold)
                    print(f"{SOURCE} A4 {METHOD} fold {fold} independently matched on H100", flush=True)
            if not fits_complete():
                record("waiting_for_a1")
                if ready_only:
                    return
                sleep(30)
        record("scoring")
        for fold in folds:
            if any((root / "paired-folds" / f"{fold}.{lane}.json").is_file() for lane in grouped.LANES):
                score_pair(root, runs, fits, baseline, fold, measure)
                completed.add(fold)
    grouped.run(payload, SOURCE, METHOD)
    completed.update(folds)
    record("verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--ready-only", action="store_true", help="Score available pairs and release the GPU")
    args = parser.parse_args()
    run(args.payload.resolve(), ready_only=args.ready_only)
