"""Score S02 B07 A4 on CCI as independent A1 fold pairs become available."""

import argparse
import fcntl
from importlib import metadata
import json
import os
from pathlib import Path
import socket
from time import monotonic, sleep

from biowm import s02_observation_update as a4
from biowm.acp_coordination import fresh_record
from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.prefix_models import runtime_lock
from biowm.registry import Registry
from biowm.s02_a4_followup import check_comparator, reference, run_method
from biowm.s02_benchmark import digest
from biowm.s02_models import load_frozen
from scripts.publish_s02_a4_followup import publish


METHOD = "B07"
FOLDS = {"1", "2", "3", "4", "5"}
ACCEPTED = "h100_observation_update_replays_verified"


def a1_pending(payload):
    baseline, primary, replay = a4.paths(payload, METHOD)
    plan = read_document(baseline / "run-spec.json")
    if (plan["source"], plan["task"], set(plan["splits"])) != ("S02", "A1", FOLDS):
        raise ValueError("Unexpected S02 A1 source or fold membership")
    pending = []
    for lane, run in zip(a4.LANES, (primary, replay), strict=True):
        path = run / "summary.json"
        if not path.is_file():
            pending.append(lane)
            continue
        summary = read_document(path)
        if ((summary["source"], summary["task"], summary["variant"]) != ("S02", "A1", plan["variant"])
                or set(summary["folds"]) != FOLDS or any(set(row) != {METHOD} for row in summary["folds"].values())):
            raise ValueError(f"S02 B07 {lane} summary does not cover the five frozen A1 folds")
    return pending


def accepted(payload):
    path = payload / "runs/S02/a4-b07-verification.json"
    if not path.is_file():
        return False
    receipt = read_document(path)
    return (tuple(receipt.get(key) for key in ("source", "task", "method", "status")) == ("S02", "A4", METHOD, ACCEPTED)
            and set(receipt.get("folds", {})) == FOLDS)


def record(batch, state, **details):
    write_json(batch / "status.json", {"state": state, "pid": os.getpid(), **details})


def paired_folds(fits):
    return [fold for fold in sorted(FOLDS) if all(
        (fit / f"{METHOD}.fold-{fold}.{suffix}").is_file()
        for fit in fits for suffix in ("metrics.json", "pt"))]


def a1_binding(batch, baseline, primary, original, fold):
    fit_spec = read_document(primary / "run-spec.json")
    runtime = read_document(primary / "runtime-lock.json")
    if (fit_spec["baseline_protocol_sha256"] != digest(baseline / "run-spec.json")
            or fit_spec["splits"] != original["splits"] or fit_spec["methods"] != [METHOD]
            or any(digest(Path(a4.__file__).with_name(name)) != value
                   for name, value in fit_spec["source_code_sha256"].items())):
        raise ValueError("S02 A4 requires the frozen A1 protocol, scorer and H100 runtime")
    stem = f"{METHOD}.fold-{fold}"
    metric_name, checkpoint_name = f"{stem}.metrics.json", f"{stem}.pt"
    name = f"fold-{fold}.metrics.json"
    binding = {"a1_plan": digest(primary / "run-spec.json"), "a1_runtime": digest(primary / "runtime-lock.json"),
               "a1_baseline_metric": digest(baseline / name), "a1_metrics": digest(primary / metric_name),
               "a4_reference": digest(batch / "reference-lock.json"), "a4_scorer": digest(Path(a4.__file__))}
    return binding, runtime, metric_name, checkpoint_name


def score_lane(early, lane, fit, fold, binding, checkpoint_name, runtime, matched, measure):
    early.mkdir(parents=True, exist_ok=True)
    path = early / f"{fold}.{lane}.json"
    lane_binding = {**binding, "a1_checkpoint": digest(fit / checkpoint_name)}
    if path.is_file():
        saved = read_document(path)
        if saved["inputs"] != lane_binding:
            raise ValueError(f"S02 A4 {lane} fold {fold} inputs changed after scoring")
        row = saved["metrics"]
    else:
        print(f"S02 A4 {METHOD} {lane} fold {fold} starts on H100", flush=True)
        row = measure(fit, fold, runtime)
    check_comparator(row, matched[fold], METHOD, fold)
    return path, lane_binding, row


def score_pair(batch, baseline, fits, original, matched, fold, measure):
    primary, replay = fits
    binding, runtime, metric_name, checkpoint_name = a1_binding(batch, baseline, primary, original, fold)
    if (digest(replay / "run-spec.json") != binding["a1_plan"]
            or digest(replay / "runtime-lock.json") != binding["a1_runtime"]
            or digest(replay / metric_name) != binding["a1_metrics"]
            or not equal_checkpoint(primary / checkpoint_name, replay / checkpoint_name)):
        raise ValueError(f"S02 A1 independent replay differs on fold {fold}")
    root = batch / METHOD
    early = root / "paired-folds"
    records = {}
    measured = False
    for lane, fit in zip(a4.LANES, fits, strict=True):
        measured |= not (early / f"{fold}.{lane}.json").is_file()
        path, lane_binding, row = score_lane(early, lane, fit, fold, binding, checkpoint_name, runtime, matched, measure)
        if lane == "replay" and row != records["primary"]:
            raise ValueError(f"S02 A4 independent replay differs on fold {fold}")
        write_json(path, {"inputs": lane_binding, "metrics": row}, freeze=True)
        records[lane] = row
    for lane, row in records.items():
        output = root / lane
        output.mkdir(exist_ok=True)
        write_json(output / f"fold-{fold}.metrics.json", row, freeze=True)
    if measured:
        print(f"S02 A4 {METHOD} fold {fold} verified on H100 ({records['primary']['scored_windows']} windows)", flush=True)


def await_cci_reservation(store):
    name = "S02/A4/B07"
    acknowledged_at = None
    deadline = monotonic() + 140
    while monotonic() < deadline:
        cci = fresh_record(store / "cci-acp2-drain.json", 45)
        acp = fresh_record(store / "acp2-status.json", 60)
        if (cci and cci.get("monitor_host", cci["host"]) == socket.gethostname()
                and cci["reserved"].get(name) == os.getpid()):
            if acknowledged_at is None:
                acknowledged_at = cci["updated_utc"]
            if (acp and acp["status"] == "running" and acp["updated_utc"] > acknowledged_at
                    and cci["acp"] == {key: acp[key] for key in ("host", "pid")}
                    and all(worker["job"] != name for worker in acp["workers"].values())):
                return
        else:
            acknowledged_at = None
        sleep(2)
    raise RuntimeError("CCI ownership was not observed by the active ACP coordinator")


def run(payload, batch, *, wait, ready_only=False, cci_primary_fold=None):
    if accepted(payload):
        record(batch, "accepted")
        return
    pending = a1_pending(payload)
    if pending and not (wait or ready_only):
        record(batch, "waiting_for_a1", pending=sorted(pending))
        return

    baseline, primary, replay = a4.paths(payload, METHOD)
    fits = primary, replay
    context = None
    completed = set()

    def load_context():
        original, fields = load_frozen(baseline, payload / "data/manifests/S02.json", 4)
        return original, fields, reference(payload, batch, baseline, original["splits"]), Registry.load()

    def measure(fit, fold, expected):
        original, fields, _, registry = context
        device, lock = runtime_lock(METHOD, "cuda")
        lock["packages"]["pandas"] = metadata.version("pandas")
        if lock != expected:
            raise ValueError("S02 A4 requires the independently replayed B07 H100 runtime")
        return a4.score_fold(baseline, fit, original, fields, METHOD, fold, device, registry)

    if cci_primary_fold is not None:
        fold = cci_primary_fold
        await_cci_reservation(payload.parent)
        context = load_context()
        original, _, matched, _ = context
        binding, runtime, _, weight = a1_binding(batch, baseline, primary, original, fold)
        record(batch, "scoring", fold=fold, lane="primary")
        path, lane_binding, row = score_lane(batch / METHOD / "paired-folds", "primary", primary, fold,
                                            binding, weight, runtime, matched, measure)
        write_json(path, {"inputs": lane_binding, "metrics": row}, freeze=True)
        print(f"S02 A4 {METHOD} primary fold {fold} saved; independent replay is pending", flush=True)

    while pending:
        ready = [fold for fold in paired_folds(fits) if fold not in completed]
        if ready and context is None:
            context = load_context()
        for fold in ready:
            original, _, matched, _ = context
            record(batch, "scoring", fold=fold, completed=sorted(completed), pending=sorted(pending))
            score_pair(batch, baseline, fits, original, matched, fold, measure)
            completed.add(fold)
        record(batch, "waiting_for_a1", pending=sorted(pending), completed=sorted(completed))
        pending = a1_pending(payload)
        if pending:
            if ready_only:
                return
            sleep(30)
            pending = a1_pending(payload)

    record(batch, "scoring", completed=sorted(completed))
    if context is None:
        context = load_context()
    original, fields, _, registry = context
    matched = reference(payload, batch, baseline, original["splits"])
    early = batch / METHOD / "paired-folds"
    for fold in sorted(FOLDS):
        if fold in completed or any((early / f"{fold}.{lane}.json").is_file() for lane in a4.LANES):
            score_pair(batch, baseline, fits, original, matched, fold, measure)
    run_method(payload, batch, original, fields, matched, registry, METHOD)
    publish(payload, batch, METHOD, baseline, matched)
    if not accepted(payload):
        raise ValueError("S02 B07 A4 registration did not produce the complete acceptance receipt")
    record(batch, "accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wait", action="store_true", help="Score ready fold pairs and wait for the remaining A1 folds")
    mode.add_argument("--ready-only", action="store_true", help="Score available pairs and release the GPU")
    mode.add_argument("--cci-primary-fold", choices=sorted(FOLDS),
                      help="Claim CCI ownership, score this primary fold, then complete independent replay when ready")
    mode.add_argument("--check", action="store_true", help="Report readiness without creating any artifacts")
    args = parser.parse_args()
    payload = args.payload.resolve()
    if args.check:
        print(json.dumps({"accepted": accepted(payload), "waiting_for_a1": a1_pending(payload)}))
        return
    batch = payload / "pilot-runs/S02/a4-b07-followup-h100-v1"
    batch.mkdir(parents=True, exist_ok=True)
    with (batch / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(payload, batch, wait=args.wait or args.cci_primary_fold is not None,
                ready_only=args.ready_only, cci_primary_fold=args.cci_primary_fold)
        except Exception as error:
            record(batch, "needs_review", error=str(error))
            raise


if __name__ == "__main__":
    main()
