"""Run the existing CCI acceptance entry points once independent replay is verified."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from acquire_share import atomic_json


PROJECT = Path(__file__).resolve().parents[1]
M07_A1 = "h100_independent_replay_verified"
A4_REPLAY_VERIFIED = "h100_observation_update_replays_verified"
MAX_ATTEMPTS = 2
A4_B07_FOLDS = {"S01": 2, "S02": 5, "S04": 3, "S05": 2, "S06": 4, "M02": 6, "M07": 7}
S09_REFERENCE_RUN = "a1-simple-references-h100-v1"
S09_REFERENCE_METHODS = ("mean", "linear_trend")


def read_receipt(path):
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(receipt, dict):
        raise ValueError(f"Expected a receipt object in {path}")
    return receipt


def verified(path, source, task, method, status, folds):
    report = read_receipt(path)
    return (tuple(report.get(key) for key in ("source", "task", "method", "status")) == (source, task, method, status)
            and isinstance(report.get("folds"), dict) and set(report["folds"]) == set(folds))


def acceptance_jobs(payload):
    m07 = payload / "runs/M07"
    m07_a4 = payload / "pilot-runs/M07/a4-followup-h100-v1"
    b08_a4 = m07_a4.with_name("a4-b08-matched-noise-v1")
    methods = read_receipt(m07 / "A1.h100-watch.json").get("methods", {})
    s09 = payload / "runs/S09/a1-acceptance.json"
    s09_replay = payload / "pilot-runs/S09/A1.B07-h100-verification.json"
    s09_acceptance = read_receipt(s09)

    jobs = {}
    for method in ("B06", "B07", "B08"):
        name = method.lower()
        receipt = methods.get(method, {})
        ready = (receipt.get("status") == "h100_replay_verified"
                 and receipt.get("primary_folds") == receipt.get("replay_folds") == 7
                 and receipt.get("verified_replay_folds") == list(range(1, 8)))
        command = ["scripts.publish_m07_followup", "--method", method]
        accepted = verified(m07 / f"a1-{name}-verification.json", "M07", "A1", method, M07_A1, "1234567")
        jobs[f"m07-a1-{name}"] = (ready, accepted, command)
        if method in ("B06", "B08"):
            if method == "B06":
                a4_ready = verified(m07_a4 / method / "verification.json", "M07", "A4", method, A4_REPLAY_VERIFIED, "1234567")
            else:
                a4_ready = all((b08_a4 / lane / f"fold-{fold}.json").is_file()
                               for lane in ("primary", "replay") for fold in range(1, 8))
            a4_accepted = verified(m07 / f"a4-{name}-verification.json", "M07", "A4", method, A4_REPLAY_VERIFIED, "1234567")
            jobs[f"m07-a4-{name}"] = (a4_ready and accepted, a4_accepted, [*command, "--a4"])

    ready = verified(s09_replay, "S09", "A1", "B07", "h100_replay_verified", "123")
    accepted = (s09_acceptance.get("source") == "S09" and s09_acceptance.get("task") == "A1"
                and "B07" in s09_acceptance.get("h100_independent_replay", [])
                and (s09.parent / "a1-b07-h100-v1-replay/summary.json").is_file())
    jobs["s09-a1-b07"] = (ready, accepted, ["scripts.publish_s09_a1"])

    reference_proof = s09.parent / "a1-simple-references-verification.json"
    reference_pilot = payload / "pilot-runs/S09" / S09_REFERENCE_RUN
    if reference_proof.is_file() or (reference_pilot / "primary/run-spec.json").is_file():
        proof = read_receipt(reference_proof)
        primary = s09.parent / S09_REFERENCE_RUN
        replay = primary.with_name(primary.name + "-replay")
        summary = read_receipt(primary / "summary.json")
        repeated = read_receipt(replay / "summary.json")
        plan = primary / "run-spec.json"
        accepted = (
            tuple(proof.get(key) for key in ("source", "task", "status", "methods"))
            == ("S09", "A1", "h100_simple_reference_replays_verified", list(S09_REFERENCE_METHODS))
            and isinstance(proof.get("folds"), dict) and set(proof["folds"]) == {"1", "2", "3"}
            and type(proof.get("scored_windows")) is int and proof["scored_windows"] > 0
            and proof["scored_windows"] == s09_acceptance.get("scored_windows")
            and summary.get("folds") == proof["folds"] and summary.get("methods") == proof["methods"]
            and repeated == summary and plan.is_file() and proof.get("run_spec_sha256") == sha256(plan.read_bytes()).hexdigest())
        for method in S09_REFERENCE_METHODS:
            # The paired scoring entry point owns acceptance. This watcher tracks its durable result.
            jobs[f"s09-a1-{method.replace('_', '-')}"] = (False, accepted, [])

    s02 = payload / "pilot-runs/S02/a4-b08-matched-noise-v1"
    s02_folds = "12345"
    ready = all((s02 / lane / name).is_file() for lane in ("primary", "replay")
                for name in ("summary.json", *(f"fold-{fold}.metrics.json" for fold in s02_folds)))
    accepted = verified(payload / "runs/S02/a4-b08-verification.json", "S02", "A4", "B08", A4_REPLAY_VERIFIED, s02_folds)
    jobs["s02-a4-b08"] = (ready, accepted, ["scripts.publish_s02_a4_followup", "--method", "B08"])
    requests = {
        "S02": payload / "pilot-runs/S02/a4-b07-followup-h100-v1/status.json",
        "S06": payload.parent / "cci-s06-b07-a4-followup-h100.pid",
        "M07": m07_a4 / "B07/request.json",
    }
    for source, count in A4_B07_FOLDS.items():
        request = requests.get(source, payload / "pilot-runs" / source / "cci-a4-b07-followup-h100/request.json")
        proof = payload / "runs" / source / "a4-b07-verification.json"
        if request.is_file() or proof.is_file():
            accepted = verified(proof, source, "A4", "B07", A4_REPLAY_VERIFIED, map(str, range(1, count + 1)))
            jobs[f"{source.lower()}-a4-b07"] = (False, accepted, [])
    return jobs


def b08_fold_jobs(payload):
    root = payload / "pilot-runs/M07/a4-b08-matched-noise-v1"
    fit = read_receipt(payload / "runs/M07/A1.h100-watch.json")
    a1_folds = fit.get("methods", {}).get("B08", {}).get("verified_replay_folds", [])
    jobs = {}
    for fold in range(1, 8):
        name = f"fold-{fold}.json"
        candidates = {lane: root / lane / name for lane in ("primary", "replay")}
        ready = fold in a1_folds and all(path.is_file() for path in candidates.values())
        proof = read_receipt(root / "verified-replay" / name)
        accepted = (ready and tuple(proof.get(key) for key in ("source", "task", "method", "fold", "status"))
                    == ("M07", "A4", "B08", fold, "h100_independent_fold_replay_verified")
                    and proof.get("a4_candidate_receipt_sha256") == {
                        lane: sha256(path.read_bytes()).hexdigest() for lane, path in candidates.items()})
        jobs[f"m07-a4-b08-fold-{fold}"] = (
            ready, accepted, ["scripts.publish_m07_followup", "--method", "B08", "--a4", "--fold", str(fold)])
    return jobs


def report(jobs, attempts):
    statuses = {}
    for name, (ready, accepted, _) in jobs.items():
        if accepted:
            state = "accepted"
        elif attempts[name] >= MAX_ATTEMPTS:
            state = "needs_review"
        else:
            state = "ready" if ready else "waiting_for_replay"
        statuses[name] = {"state": state, "attempts": attempts[name]}
    return statuses


def watch(payload, receipt, jobs_for_payload):
    attempts = Counter()
    while True:
        for name, (ready, accepted, args) in jobs_for_payload(payload).items():
            if ready and not accepted and attempts[name] < MAX_ATTEMPTS:
                attempts[name] += 1
                print(f"Accepting {name} (attempt {attempts[name]})", flush=True)
                result = subprocess.run([sys.executable, "-B", "-m", *args, "--payload", str(payload)], cwd=PROJECT)
                if result.returncode:
                    print(f"{name} acceptance exited {result.returncode}", flush=True)
        status = report(jobs_for_payload(payload), attempts)
        atomic_json(receipt, {"updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              "pid": os.getpid(), "jobs": status})
        states = {job["state"] for job in status.values()}
        if states <= {"accepted", "needs_review"}:
            return int(states != {"accepted"})
        sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Inspect readiness without running acceptance")
    parser.add_argument("--b08-folds-only", action="store_true", help="Verify each completed M07 B08 A1 and A4 replay")
    args = parser.parse_args()
    payload = args.payload.resolve()
    jobs_for_payload = b08_fold_jobs if args.b08_folds_only else acceptance_jobs
    name = "cci-m07-b08-fold-acceptance" if args.b08_folds_only else "cci-followup-acceptance"
    receipt = payload / "runs" / f"{name}.json"
    if args.check:
        print(json.dumps(report(jobs_for_payload(payload), Counter()), indent=2))
        return 0
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return watch(payload, receipt, jobs_for_payload)


if __name__ == "__main__":
    raise SystemExit(main())
