"""Reconcile observed optimizer-loop time in an ACP H100 allocation snapshot."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


ATTEMPT = re.compile(r"ACP device (GPU-[\w-]+); attempt (\d+)")
PROGRESS = re.compile(r"(\w+) (B\d+) fold (\d+) training( finished)?: ([\d,]+) optimizer updates, "
                      r"([\d,]+) planned batches, (\d+) training seconds")
RESTORE = re.compile(r"(\w+) (B07) fold (\d+) checkpoint restored: (\d+) prior optimizer seconds")
LANE = re.compile(r".+-(B\d+)-h100-v\d+(-replay)?")


def log_attempts(path, expected):
    payload = path.read_bytes()
    attempts = []
    for line in payload.decode("utf-8").splitlines():
        if start := ATTEMPT.fullmatch(line):
            token, order = start.groups()
            if int(order) != len(attempts) + 1:
                raise ValueError(f"ACP attempt sequence breaks in {path}")
            attempts.append({"device": token, "attempt": int(order), "observations": [], "inherited_seconds": None})
        elif restore := RESTORE.fullmatch(line):
            if (restore.groups()[:3] != expected or not attempts or attempts[-1]["observations"]
                    or attempts[-1]["inherited_seconds"] is not None):
                raise ValueError(f"Invalid ACP optimizer checkpoint timing in {path}")
            attempts[-1]["inherited_seconds"] = int(restore[4])
        elif progress := PROGRESS.fullmatch(line):
            source, method, fold, finished, completed, planned, seconds = progress.groups()
            if (source, method, fold) != expected or not attempts:
                raise ValueError(f"ACP training progress does not match its assigned fold in {path}")
            point = int(completed.replace(",", "")), int(planned.replace(",", "")), int(seconds), bool(finished)
            history = attempts[-1]["observations"]
            if ((history and (point[0] < history[-1][0]
                              or point[1] != history[-1][1]
                              or point[2] < history[-1][2] or history[-1][3]))
                    or not 0 <= point[0] <= point[1] or point[1] == 0
                    or point[2] < (attempts[-1]["inherited_seconds"] or 0)):
                raise ValueError(f"Invalid ACP optimizer timing in {path}")
            history.append(point)
    if not attempts:
        raise ValueError(f"Missing ACP device assignment in {path}")
    return attempts, sha256(payload).hexdigest()


def audit(snapshot):
    heartbeat_path = snapshot / "acp4-status.json"
    heartbeat_bytes = heartbeat_path.read_bytes()
    status = json.loads(heartbeat_bytes)
    workers = {worker["fold"]: token for token, worker in status["workers"].items()}
    if len(workers) != len(status["workers"]) or len(workers) != status["allocated_gpus"]:
        raise ValueError("The ACP snapshot must identify each occupied H100 and its one active fold")
    archive = snapshot / "acp4-folds"
    totals = Counter()
    sources = defaultdict(Counter)
    logs = []
    covered_workers = set()
    for log in sorted(archive.glob("*/*/fold-*/training.log")):
        source, run, fold_path, _ = log.relative_to(archive).parts
        fit = LANE.fullmatch(run)
        if fit is None:
            raise ValueError(f"Unexpected ACP fit path {log}")
        method, replay = fit.groups()
        number = fold_path.removeprefix("fold-")
        fold = f"{source}/{method}/{'replay' if replay else 'primary'}/{number}"
        attempts, digest = log_attempts(log, (source, method, number))
        lock_path = log.parent / "runtime-lock.json"
        lock = json.loads(lock_path.read_bytes())
        if lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"]:
            raise ValueError(f"Non-H100 fit in {run}")
        for item in attempts:
            if item["device"] not in status["workers"]:
                raise ValueError(f"ACP log {fold} names a device outside the captured allocation")
            active = item is attempts[-1] and fold in workers
            if active and item["device"] != workers[fold]:
                raise ValueError(f"Active ACP device and log disagree for {fold}")
            if active:
                covered_workers.add(fold)
            if item["observations"]:
                done, planned, seconds, finished = item["observations"][-1]
                seconds -= item["inherited_seconds"] or 0
            else:
                done, planned, seconds, finished = 0, None, 0, False
            phase = "finished" if finished else "active" if active else "ended_without_finish"
            totals[phase] += seconds
            sources[source][phase] += seconds
            logs.append({"fold": fold, "attempt": item["attempt"], "status": phase, "optimizer_updates": done,
                         "planned_updates": planned, "observed_fit_seconds": seconds, "training_log_sha256": digest})
    if covered_workers != workers.keys():
        raise ValueError("The captured ACP logs do not cover the reported workers")
    return {"allocation_heartbeat_utc": status["updated_utc"], "allocation_heartbeat_sha256": sha256(heartbeat_bytes).hexdigest(),
            "allocated_h100s": status["allocated_gpus"], "observed_attempt_counts": dict(Counter(row["status"] for row in logs)),
            "observed_h100_card_seconds": dict(totals), "observed_h100_card_hours": sum(totals.values()) / 3600,
            "per_source_h100_card_seconds": {source: dict(times) for source, times in sources.items()}, "fold_attempts": logs,
            "scope": "Sum recorded optimizer-loop wall time across the allocation's dedicated per-fold H100 workers. "
                     "Active timing uses each last logged update. Scoring, setup, scheduling, and billing use other clocks."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Captured ACP status and acp4-folds directory")
    args = parser.parse_args()
    print(json.dumps(audit(args.snapshot), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
