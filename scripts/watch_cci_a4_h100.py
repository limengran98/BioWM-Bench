"""Recover registered CCI scoring, verification, and handoff writers."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
from stat import S_ISREG
from time import sleep

from acquire_share import atomic_json
from recover_cci_h100 import (CCI_WATCHED_SERVICES, ORIGIN_B07_CASES, PROJECT,
                              S08_A4_RECOVERY_SERVICES, S08_A4_SUMMARY_SERVICE, STORE, check_host, lock_held, recovery_services,
                              service_process, supervise)
from scripts.s08_a4_parallel_state import REPLAY_SERVICE


JOBS = {
    "m07-b07-a4-h100": ("M07", "a1-b07-h100-v1", 7, "a4-followup-h100-v1/B07"),
    "s02-b07-a4-followup-h100": ("S02", "a1-binary-B07-h100-v1", 5, "a4-b07-followup-h100-v1/B07"),
    "cci-s06-b07-a4-followup-h100": ("S06", "a1-figure3-B07-h100-v1", 4, "a4-frozen-methods-h100-v1/B07"),
    **{f"{source.lower()}-a4-b07-followup-h100": (source, stem, count, "a4-origin-frame-h100-v1/B07")
       for source, (stem, count) in ORIGIN_B07_CASES.items()},
    **{name: ("S08", "a1-nuclear-prefix-B07-h100-v1", 2, "a4-preorigin-reveal-h100-v1/B07")
       for name in (*S08_A4_RECOVERY_SERVICES, S08_A4_SUMMARY_SERVICE, REPLAY_SERVICE)},
}
HANDOFF_FILES = {
    "h100-live-progress": ("H100-LIVE-PROGRESS.md", "H100-LIVE-PROGRESS.html"),
}


def job_evidence(payload, name):
    files = {}
    root = payload.parent if name in HANDOFF_FILES else payload

    def present(file):
        try:
            info = file.stat()
        except FileNotFoundError:
            return False
        if not S_ISREG(info.st_mode) or not info.st_size:
            return False
        files[str(file.relative_to(root))] = (info.st_size, info.st_mtime_ns)
        return True

    if name in HANDOFF_FILES:
        for filename in HANDOFF_FILES[name]:
            present(root / filename)
        return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), []

    source, stem, count, path = JOBS[name]
    first = payload / "runs" / source / stem
    fits = first, first.with_name(first.name + "-replay")
    scored = payload / "pilot-runs" / source / path
    bindings = [present(directory / name) for directory in fits for name in ("run-spec.json", "runtime-lock.json")]
    for directory in fits:
        present(directory / "summary.json")
    paired = []
    for fold in range(1, count + 1):
        metric = f"{'B07.' if source != 'M07' else ''}fold-{fold}.metrics.json"
        paths = (metric, f"B07.fold-{fold}.pt")
        if source != "S02":
            paths += (f"fold-{fold}.json",)
        inputs = [present(directory / file) for directory in fits for file in paths]
        if all(bindings) and all(inputs):
            paired.append(fold)
        for lane in ("primary", "replay"):
            present(scored / lane / f"fold-{fold}.metrics.json")
            present(scored / "paired-folds" / f"{fold}.{lane}.json")
    for filename in ("a4-persistence-verification.json", "a4-acceptance.json", "a1-b07-verification.json"):
        present(first.parent / filename)
    if source == "S08":
        present(scored.parent / "request.json")
        present(scored.parent / "paired-summary.json")
        present(scored.parent / "publication-staging/manifest.json")
        for path in scored.parent.glob("B*/verification.json"):
            present(path)
        for path in (scored / "ready-folds").rglob("*.json"):
            present(path)
    digest = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return digest, paired


def observe(store, service, prior):
    name, command, lock, log = service
    digest, paired = job_evidence(store / "payload", name)
    seen = {"paired_a1_folds": paired, "evidence": digest, "last_recovery_evidence": prior.get("last_recovery_evidence"),
            "missing_polls": 0, "log": str(log.relative_to(store))}
    pid = service_process(name, store / f"{name}.pid", command)
    if pid or lock_held(lock):
        return {**seen, "state": "running", "pid": pid}
    missed = min(2, prior.get("missing_polls", 0) + 1) if prior.get("evidence") == digest else 1
    seen["missing_polls"] = missed
    if missed < 2:
        return {**seen, "state": "confirming_exit"}
    if seen["last_recovery_evidence"] == digest:
        return {**seen, "state": "recovery_needs_review"}
    try:
        supervise(*service, False)
    except (OSError, RuntimeError) as error:
        return {**seen, "state": "recovery_error", "error": str(error), "last_recovery_evidence": digest}
    return {**seen, "state": "recovery_checked", "last_recovery_evidence": digest}


def watch(python, receipt):
    try:
        saved = json.loads(receipt.read_bytes())["jobs"]
    except (OSError, ValueError, KeyError):
        saved = {}
    previous = {name: {"last_recovery_evidence": item.get("last_recovery_evidence")} for name, item in saved.items()}
    while True:
        delay = 1
        with (STORE / ".cci-recovery.lock").open("a") as guard:
            try:
                fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                jobs = {}
                for service in recovery_services(python):
                    name = service[0]
                    if name not in CCI_WATCHED_SERVICES:
                        continue
                    try:
                        jobs[name] = observe(STORE, service, previous.get(name, {}))
                    except OSError as error:
                        jobs[name] = {**previous.get(name, {}), "state": "check_error", "error": str(error)}
                atomic_json(receipt, {"updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     "host": socket.gethostname(), "pid": os.getpid(), "jobs": jobs})
                if not jobs:
                    return
                previous = jobs
                delay = 30
        sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    check_host()
    python = os.environ.get("BIOWM_BASE_PYTHON", str(PROJECT / "../miniconda3/envs/ops-reporter/bin/python"))
    with (STORE / ".cci-a4-watch.lock").open("a") as owner:
        fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch(python, STORE / "payload/runs/cci-a4-watch.json")


if __name__ == "__main__":
    main()
