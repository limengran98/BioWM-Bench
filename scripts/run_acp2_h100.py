#!/usr/bin/env python3
"""Finish the frozen BioWM A1 and A4 queue on two H100s."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep

from acquire_share import atomic_json
from biowm.acp_coordination import fresh_record, write_status_record
from biowm.evidence import read_document
from run_acp_h100 import (MAX_ATTEMPTS, PROJECT, STORE, Plan, claim_allocation, handle_signal, launch_priority,
                         lock_file, preflight, publish, reconcile_outputs, start_fold,
                         stop_workers, valid_ready, visible_gpus)
from stage_cci_followup_index import replay_key, replays
from watch_cci_a4_h100 import JOBS
from watch_cci_acceptance import A4_REPLAY_VERIFIED, M07_A1, verified


LANES = ("primary", "replay")
M07_FOLDS = range(1, 8)
A4_MODULES = {
    "M07": "scripts.run_m07_b07_a4",
    "S02": "scripts.run_s02_b07_a4_followup",
    "S06": "scripts.run_s06_b07_a4_followup",
}


@dataclass(frozen=True)
class A4:
    source: str
    stem: str
    count: int
    root: Path
    payload: Path

    @property
    def name(self):
        return f"{self.source}/A4/B07"

    @property
    def authority(self):
        return self.payload / "runs" / self.source

    @property
    def fits(self):
        first = self.authority / self.stem
        return first, first.with_name(first.name + "-replay")

    @property
    def folds(self):
        return range(1, self.count + 1)

    @property
    def accepted(self):
        return verified(self.authority / "a4-b07-verification.json", self.source, "A4", "B07",
                        A4_REPLAY_VERIFIED, map(str, self.folds))

    @property
    def state_file(self):
        if self.source == "S02":
            return self.root.parent / "status.json"
        if self.source in ("S06", "M07"):
            return self.root / "status.json"
        return self.root.parent.with_name("cci-a4-b07-followup-h100") / "status.json"

    @property
    def locks(self):
        if self.source == "S06":
            return (self.payload.parent / "cci-s06-b07-a4-followup-h100.lock", self.root / ".lock")
        return (self.state_file.with_name(".lock"),)

    @property
    def module(self):
        return A4_MODULES.get(self.source, "scripts.run_origin_a4_b07_h100")

    def command(self):
        args = [sys.executable, "-B", "-u", "-m", self.module, "--payload", str(self.payload), "--ready-only"]
        if self.source not in A4_MODULES:
            args.extend(("--source", self.source))
        if self.source == "S06":
            args = ["flock", "-n", "-E", "75", str(self.locks[0]), *args]
        return args

    def scored(self, fold):
        suffix = f"fold-{fold}.metrics.json"
        return all((self.root / lane / suffix).is_file() for lane in LANES)

    def ready(self):
        if self.accepted:
            return ()
        finalize = (m07_accepted(self.payload) if self.source == "M07"
                    else all((fit / "summary.json").is_file() for fit in self.fits))
        ready = []
        for fold in self.folds:
            metric = f"{'' if self.source == 'M07' else 'B07.'}fold-{fold}.metrics.json"
            names = ["run-spec.json", "runtime-lock.json", metric, f"B07.fold-{fold}.pt"]
            if self.source != "S02":
                names.append(f"fold-{fold}.json")
            if not self.scored(fold) and all((fit / name).is_file() for fit in self.fits for name in names):
                ready.append(fold)
        return (*ready, "finalize") if finalize else tuple(ready)


def a4_jobs(payload):
    return [A4(source, stem, count, payload / "pilot-runs" / source / root, payload)
            for source, stem, count, root in JOBS.values()]


def m07_trials(payload):
    primary = payload / "runs/M07/a1-b07-h100-v1"
    return dict(zip(LANES, (primary, primary.with_name(primary.name + "-replay")), strict=True))


def m07_missing(trial):
    return tuple(fold for fold in M07_FOLDS
                 if not all((trial / name).is_file() for name in
                            (f"fold-{fold}.json", f"fold-{fold}.metrics.json", f"B07.fold-{fold}.pt")))


def m07_accepted(payload):
    return verified(payload / "runs/M07/a1-b07-verification.json", "M07", "A1", "B07",
                    M07_A1, map(str, M07_FOLDS))


def available(paths):
    with ExitStack() as locks:
        return all(locks.enter_context(lock_file(path)) is not None for path in paths)


def preflight_two(plan, devices):
    subprocess.run([sys.executable, "-B", "-c", "import torch; assert torch.cuda.device_count() == 2"],
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices)}, check=True)
    lock_paths = [trial / "runtime-lock.json" for trial in m07_trials(plan.payload).values()]
    preflight(plan, devices, extra_locks=lock_paths)


def report_plan(plan, jobs):
    missing = plan.missing()
    print(f"Existing ACP queue: {len(missing)} unfinished A1 fold executions")
    for lane, trial in m07_trials(plan.payload).items():
        print(f"M07 A1 B07 {lane}: {len(m07_missing(trial))} unfinished, folds {m07_missing(trial)}")
    for job in jobs:
        missing = [] if job.accepted else [fold for fold in job.folds if not job.scored(fold)]
        print(f"{job.name}: {len(missing)} unfinished pairs, folds {missing}, ready {job.ready()}")


def start_auxiliary(name, args, token, owner):
    log = STORE / "acp2-logs" / f"{name.replace('/', '-')}.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as stream:
        print(f"START {name} on {token} at {datetime.now(timezone.utc).isoformat()}", file=stream, flush=True)
        return subprocess.Popen(args, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT,
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": token}, start_new_session=True,
                                pass_fds=(owner.fileno(),))


def status(plan, devices, jobs, workers, state, queue, waiting):
    write_status_record(STORE / "acp2-status.json", {
        "status": state, "host": socket.gethostname(), "pid": os.getpid(), "gpus": devices,
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "owns_a1_queue": queue is not None,
        "workers": {gpu: {"job": name, "pid": child.pid} for gpu, (name, _, child) in workers.items()},
        "a1_folds_remaining": len(plan.missing()),
        "m07_folds_remaining": {lane: list(m07_missing(trial)) for lane, trial in m07_trials(plan.payload).items()},
        "a4_pairs_remaining": {job.source: [fold for fold in job.folds if not job.scored(fold)]
                               for job in jobs if not job.accepted},
        "waiting": sorted(waiting),
    })


def cci_handoff():
    path = STORE / "cci-acp2-drain.json"
    try:
        record = read_document(path)
    except FileNotFoundError:
        return None
    if record.get("status") == "drained":
        return record
    active = fresh_record(path, 100)
    if active and active.get("acp") == {"host": socket.gethostname(), "pid": os.getpid()}:
        return active
    return None


@contextmanager
def claim_two():
    folder = STORE / ".acp2-coordinator"
    folder.mkdir()
    identity = folder / "owner.json"
    try:
        atomic_json(identity, {"host": socket.gethostname(), "pid": os.getpid()})
        yield
    finally:
        identity.unlink(missing_ok=True)
        folder.rmdir()


def old_acp_released():
    try:
        old = read_document(STORE / "acp4-status.json")
    except FileNotFoundError:
        return True
    return old.get("status") in {"completed", "stopped"} and not old.get("workers")


def finish_m07(payload):
    trials = m07_trials(payload)
    if m07_accepted(payload) or not all((trial / "summary.json").is_file() for trial in trials.values()):
        return
    lock = payload / "runs/M07/.publish-b07-followup.lock"
    if available([trial / ".lock" for trial in trials.values()]):
        with lock_file(lock) as owner:
            if owner is not None and not m07_accepted(payload):
                from biowm.bergen_benchmark import write_json
                from scripts.publish_m07_followup import a1_receipt

                write_json(lock.parent / "a1-b07-verification.json", a1_receipt(payload, "B07"), freeze=True)


def finish_index(plan):
    expected = [replay_key("m07-a1-b07"),
                *(replay_key(f"{job.source.lower()}-a4-b07") for job in a4_jobs(plan.payload))]
    if publish(plan, STORE, additional_jobs=[replay[3] for replay in expected]) != 0:
        raise RuntimeError("The completed A1 runs did not pass the formal index reconciliation")
    if not set(expected) <= replays(plan.runs / "index"):
        raise RuntimeError("The formal index still omits an accepted M07 A1 or B07 A4 replay")


def execute(plan, devices, jobs, owner):
    stages = STORE / "acp4-folds"
    trials = m07_trials(plan.payload)
    workers = {}
    attempts = {}
    rejected = set()
    last_report = 0
    state = "stopped"
    queue = None
    waiting = set()
    with ExitStack() as claims:
        try:
            while True:
                for gpu, (name, identity, child) in list(workers.items()):
                    code = child.poll()
                    if code is None:
                        continue
                    del workers[gpu]
                    print(f"EXIT {name} status={code}", flush=True)
                    if code == 75:
                        attempts.pop(identity, None)

                waiting.clear()
                generic = plan.missing()
                if queue is None and old_acp_released() and not (STORE / ".acp4-coordinator").exists():
                    probe = ExitStack()
                    try:
                        probe.enter_context(claim_allocation(STORE))
                    except RuntimeError:
                        probe.close()
                    else:
                        acquired = probe.enter_context(lock_file(STORE / ".acp4-h100.lock"))
                        if acquired is None or not old_acp_released():
                            probe.close()
                        else:
                            queue = acquired
                            claims.enter_context(probe)
                if queue is None and generic:
                    waiting.add("existing ACP A1 allocation")

                handoff = cci_handoff()
                if handoff and not any(name.startswith("M07/A1/B07/") for name in handoff["reserved"]):
                    finish_m07(plan.payload)
                if handoff is None:
                    waiting.add("CCI handoff acknowledgment")
                if not generic and not workers and m07_accepted(plan.payload) and all(job.accepted for job in jobs):
                    if queue is None:
                        waiting.add("existing ACP index reconciliation")
                    else:
                        finish_index(plan)
                        state = "completed"
                        return

                free = [device for device in devices if device not in workers]
                active = {name for name, _, _ in workers.values()}
                ready = []
                for job in jobs if handoff else ():
                    folds = job.ready()
                    if not folds or job.name in active:
                        continue
                    if job.name in handoff["reserved"] or not available(job.locks):
                        waiting.add(job.name)
                        continue
                    ready.append((job.name, (job.name, folds), job.command()))
                for lane, trial in trials.items() if handoff else ():
                    name = f"M07/A1/B07/{lane}"
                    if (trial / "summary.json").is_file() or name in active:
                        continue
                    if name in handoff["reserved"] or not available([trial / ".lock"]):
                        waiting.add(name)
                        continue
                    ready.append((name, (name, m07_missing(trial)),
                                  ["bash", str(PROJECT / "scripts/run_m07_h100.sh"), "--b07-trial", lane]))

                if queue is not None:
                    changed, legacy = reconcile_outputs(plan, stages, rejected)
                    if changed:
                        publish(plan, STORE)
                    folds = sorted((fold for fold in plan.missing() if fold.name not in active
                                    and valid_ready(fold, plan, stages, rejected, legacy)), key=launch_priority)
                    ready.extend((fold.name, fold, None) for fold in folds)
                    waiting.update(f"{case.source}/{case.method}/{phase}" for case, phase in legacy)
                exhausted = {fold.name for fold in rejected if fold in plan.missing()}
                exhausted.update(name for name, identity, _ in ready if attempts.get(identity, 0) >= MAX_ATTEMPTS)
                ready = [(name, identity, cmd) for name, identity, cmd in ready
                         if attempts.get(identity, 0) < MAX_ATTEMPTS]
                for gpu, (name, identity, cmd) in zip(free, ready):
                    attempt = attempts[identity] = attempts.get(identity, 0) + 1
                    child = (start_auxiliary(name, cmd, gpu, owner) if cmd
                             else start_fold(identity, gpu, plan, STORE, stages, attempt, queue.fileno(),
                                             additional_locks=(owner.fileno(),)))
                    workers[gpu] = name, identity, child
                    print(f"START {name} on {gpu} PID {child.pid}", flush=True)
                if not workers and exhausted:
                    raise RuntimeError(f"Review exhausted work in acp2-logs or acp4-folds: {sorted(exhausted)}")
                if not workers and not waiting and queue is not None:
                    # Recheck because reconciliation may have just published the last missing result.
                    if plan.missing():
                        raise RuntimeError("No runnable A1 folds remain, but canonical results are incomplete")
                now = monotonic()
                if now >= last_report:
                    status(plan, devices, jobs, workers, "running", queue, waiting)
                    print(f"STATUS {len(workers)}/2 H100s active, waiting: {', '.join(sorted(waiting)) or 'none'}",
                          flush=True)
                    last_report = now + 30
                sleep(5)
        finally:
            stop_workers([child for _, _, child in workers.values()])
            status(plan, devices, jobs, {}, state, queue, waiting)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Report the frozen queue without GPU work")
    mode.add_argument("--preflight", action="store_true", help="Validate the actual two-H100 allocation")
    args = parser.parse_args()
    plan = Plan(STORE / "payload")
    jobs = a4_jobs(plan.payload)
    report_plan(plan, jobs)
    if args.plan:
        return
    devices = visible_gpus(2)
    preflight_two(plan, devices)
    if args.preflight:
        return
    with claim_two(), lock_file(STORE / ".acp2-h100.lock") as owner:
        if owner is None:
            raise RuntimeError("A two-H100 coordinator or its workers already hold this queue")
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        execute(plan, devices, jobs, owner)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"ERROR: {error}")
