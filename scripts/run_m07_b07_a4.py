"""Score M07 B07 on CCI as each independent A1 fold pair becomes available."""

import argparse
import fcntl
from os import getpid
from pathlib import Path
from time import sleep

from biowm import m07_a4_followup as followup
from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.m07_a4 import FOLDS, LANES, VARIANT, weight_name
from biowm.m07_benchmark import M07
from biowm.prefix_models import runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from scripts.publish_m07_followup import a1_fold, a1_protocol, a1_receipt, publish_a4


METHOD = "B07"
VERIFIED = "h100_observation_update_replays_verified"


def ready_folds(first, replay):
    return [fold for fold in FOLDS if all((run / name).is_file() for run in (first, replay)
            for name in (f"fold-{fold}.json", followup.METRICS[fold], weight_name(METHOD, fold)))]


def phase(root, name, completed, *, fold=None):
    write_json(root / "status.json", {"pid": getpid(), "status": name, "completed": completed, "fold": fold})


def score_pair(root, a1_inputs, request, fold, measure):
    first, replay, baseline, plan, _ = a1_inputs
    binding, _ = a1_fold(first, replay, baseline, plan, METHOD, fold)
    name = followup.METRICS[fold]
    binding.update(a1_fold_metrics_sha256=digest(first / name),
                   a1_protocol_sha256=request["a1_protocol_sha256"],
                   a4_reference_sha256=request["a4_reference_sha256"],
                   scoring_code_sha256=digest(Path(followup.__file__)))
    binding_path = root / f"fold-{fold}.binding.json"
    if any((root / lane / name).is_file() for lane in LANES) and not binding_path.is_file():
        raise ValueError(f"M07 B07 A4 is missing the original fold {fold} binding")
    write_json(binding_path, binding, freeze=True)
    first_file = root / "primary" / name
    for lane, run in zip(LANES, (first, replay), strict=True):
        path = root / lane / name
        if not path.is_file():
            print(f"M07 A4 B07 {lane} fold {fold} starts on H100", flush=True)
            record = measure(run, fold)
            if lane == "replay" and record != read_document(first_file):
                raise ValueError(f"M07 B07 A4 independent replay differs on fold {fold}")
            write_json(path, record, freeze=True)
        if lane == "replay" and path.read_bytes() != first_file.read_bytes():
            raise ValueError(f"M07 B07 A4 saved replay differs on fold {fold}")


def run(payload, *, ready_only=False):
    runs = payload / "runs/M07"
    root = payload / "pilot-runs/M07/a4-followup-h100-v1/B07"
    reference = runs / "a4-origin-frame-h100-v1/run-spec.json"
    receipt_path = runs / "a4-acceptance.json"
    accepted = runs / "a4-b07-verification.json"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if accepted.is_file():
            return
        a1_inputs = a1_protocol(payload, METHOD)
        first, replay, _, plan, runtime = a1_inputs
        proof = read_document(receipt_path)
        a4 = read_document(reference)
        if ((proof["source"], proof["task"], proof["variant"], proof["status"]) != ("M07", "A4", VARIANT, VERIFIED)
                or proof["run_spec_sha256"] != digest(reference)
                or proof["baseline_protocol_sha256"] != plan["baseline_protocol_sha256"]
                or a4["splits"] != plan["splits"] or set(proof["folds"]) != set(FOLDS)):
            raise ValueError("M07 B07 A4 requires the accepted persistence and acquisition folds")
        request = {"source": "M07", "task": "A4", "method": METHOD,
                   "a4_reference_sha256": digest(receipt_path), "a1_protocol_sha256": digest(first / "run-spec.json"),
                   "a1_runtime_sha256": digest(first / "runtime-lock.json"), "folds": list(FOLDS)}
        write_json(root / "request.json", request, freeze=True)
        for lane in LANES:
            (root / lane).mkdir(exist_ok=True)
        registry, device, groups = None, None, None

        def measure(run, fold):
            return followup.evaluate(groups, plan["splits"][fold], fold, METHOD, run,
                                     proof["folds"][fold], registry, device)

        completed = [fold for fold in FOLDS if all((root / lane / followup.METRICS[fold]).is_file() for lane in LANES)]
        for fold in completed:
            score_pair(root, a1_inputs, request, fold, measure)
        phase(root, "waiting_for_a1", completed)
        print("M07 A4 B07 waits for paired A1 folds", flush=True)
        while len(completed) < len(FOLDS):
            ready = [fold for fold in ready_folds(first, replay) if fold not in completed]
            if ready and groups is None:
                device, scored_runtime = runtime_lock(METHOD, "cuda")
                if scored_runtime != runtime:
                    raise ValueError("M07 B07 A4 requires the original H100 runtime")
                _, groups, _ = M07().load(payload / "data/manifests/M07.json")
                registry = Registry.load()
                write_json(root / "runtime-lock.json", scored_runtime, freeze=True)
            for fold in ready:
                phase(root, "scoring", completed, fold=fold)
                score_pair(root, a1_inputs, request, fold, measure)
                completed.append(fold)
                phase(root, "waiting_for_a1", completed)
            if len(completed) < len(FOLDS):
                if ready_only:
                    return
                sleep(30)
        a1_path = runs / "a1-b07-verification.json"
        phase(root, "waiting_for_a1_acceptance", completed)
        while not a1_path.is_file():
            if ready_only:
                return
            sleep(30)
        a1 = a1_receipt(payload, METHOD)
        if a1 != read_document(a1_path) or request["a4_reference_sha256"] != digest(receipt_path):
            raise ValueError("M07 B07 A4 needs the original accepted A1 and A4 evidence")
        if groups is None:
            _, groups, _ = M07().load(payload / "data/manifests/M07.json")
        frozen = followup.freeze(payload, root, reference, proof, METHOD, groups)
        if not followup.verify(payload, root, frozen, METHOD, runtime):
            raise ValueError("M07 B07 A4 could not verify all frozen folds")
        publish_a4(payload, root.parent, METHOD, a1)
        phase(root, "verified", sorted(completed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--ready-only", action="store_true", help="Score available pairs and release the GPU")
    args = parser.parse_args()
    run(args.payload.resolve(), ready_only=args.ready_only)


if __name__ == "__main__":
    main()
