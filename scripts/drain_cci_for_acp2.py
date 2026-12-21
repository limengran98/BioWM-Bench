#!/usr/bin/env python3
"""Release waiting CCI jobs after two H100s pass ACP preflight."""

import argparse
import ctypes
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import socket
import subprocess
from time import monotonic, sleep

from acquire_share import atomic_json
from biowm.acp_coordination import fresh_record
from run_acp_h100 import PROJECT, STORE, lock_file
from run_acp2_h100 import a4_jobs, available, m07_trials
from watch_cci_acceptance import acceptance_jobs, read_receipt
from watch_m07_h100 import active_workers, command


WAITING = {"waiting_for_a1", "waiting_for_cci", "waiting_for_a1_acceptance"}
TIMER_WAIT = {"do_select", "hrtimer_nanosleep", "do_nanosleep"}
RECOVERY = {"m07-h100-watch": "watch_m07_h100.py", "cci-a4-watch": "watch_cci_a4_h100.py"}


def open_process(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    if os.uname().machine not in {"x86_64", "aarch64"}:
        raise RuntimeError("This Linux architecture requires Python with pidfd_open")
    # The pinned Python was built without the glibc pidfd_open wrapper.
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.restype = ctypes.c_long
    fd = syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return fd


def proc_state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return None


def sleeping(pid):
    try:
        return proc_state(pid) == "S" and Path(f"/proc/{pid}/wchan").read_text().strip() in TIMER_WAIT
    except (FileNotFoundError, ProcessLookupError):
        return False


def a4_workers(jobs):
    modules = {job.module for job in jobs}
    payload = str(jobs[0].payload)
    for proc in Path("/proc").glob("[0-9]*"):
        pid = int(proc.name)
        args = command(pid)
        if modules.isdisjoint(args) or payload not in args:
            continue
        for job in jobs:
            if job.module in args and (job.source not in {"S01", "S04", "S05", "M02"} or job.source in args):
                yield job, pid


def waiting_job(job, pid):
    value = read_receipt(job.state_file)
    return value.get("pid") == pid and value.get("state", value.get("status")) in WAITING


def release_waiter(job, pid):
    if not waiting_job(job, pid) or not sleeping(pid):
        return False
    args = command(pid)
    try:
        descriptor = open_process(pid)
    except ProcessLookupError:
        return False
    try:
        if not args or command(pid) != args or not sleeping(pid) or not waiting_job(job, pid):
            return False
        signal.pidfd_send_signal(descriptor, signal.SIGSTOP)
        try:
            deadline = monotonic() + 1
            while proc_state(pid) not in {None, "T", "Z"} and monotonic() < deadline:
                sleep(0.01)
            if proc_state(pid) != "T" or not waiting_job(job, pid):
                return False
            signal.pidfd_send_signal(descriptor, signal.SIGTERM)
            print(f"Released idle {job.name}, CCI PID {pid}", flush=True)
            return True
        finally:
            signal.pidfd_send_signal(descriptor, signal.SIGCONT)
    except ProcessLookupError:
        return False
    finally:
        os.close(descriptor)


def stop_recovery_watchers():
    for name, filename in RECOVERY.items():
        try:
            pid = int((STORE / f"{name}.pid").read_text())
            descriptor = open_process(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
        try:
            script = str(PROJECT / "scripts" / filename)
            if script in command(pid):
                signal.pidfd_send_signal(descriptor, signal.SIGTERM)
                print(f"Stopped CCI retry service {name}, PID {pid}", flush=True)
        except ProcessLookupError:
            pass
        finally:
            os.close(descriptor)
    return available([STORE / ".cci-a4-watch.lock", STORE / "payload/runs/M07/.cci-a1-h100-watch.lock"])


def old_workers(payload, jobs):
    trials = m07_trials(payload)
    m07 = active_workers(payload / "runs/M07")
    reserved = {f"M07/A1/B07/{name}": pid for pid, worker in m07.items()
                for name, trial in trials.items() if (worker["method"], worker["run"]) == ("B07", trial.name)}
    reserved.update((job.name, pid) for job, pid in a4_workers(jobs))
    return reserved


def remote_reservations(record, host, stopped_host):
    previous = record.get("host")
    if record.get("status") == "draining" and previous not in {None, host, stopped_host}:
        local = record.get("monitor_reservations", {})
        return {name: pid for name, pid in record["reserved"].items() if name not in local}
    return {}


def drain(payload, jobs, *, stopped_host=None):
    path = STORE / "cci-acp2-drain.json"
    host = socket.gethostname()
    while True:
        acp = fresh_record(STORE / "acp2-status.json", 100)
        owner = read_receipt(STORE / ".acp2-coordinator/owner.json")
        existing = read_receipt(path)
        if existing.get("status") == "drained":
            return
        author = existing.get("monitor_host", existing.get("host"))
        if author not in {host, None} and fresh_record(path, 100):
            sleep(10)
            continue
        if (acp and acp.get("status") == "running" and acp.get("host") != host
                and len(acp.get("gpus", [])) == 2 and owner == {key: acp[key] for key in ("host", "pid")}):
            with lock_file(STORE / ".cci-recovery.lock") as recovery:
                if recovery is not None and stop_recovery_watchers():
                    reserved = old_workers(payload, jobs)
                    ready, accepted, _ = acceptance_jobs(payload)["m07-a1-b07"]
                    receipt = payload / "runs/cci-followup-acceptance"
                    if ready and not accepted and not available([receipt.with_suffix(".lock")]):
                        reserved["M07/A1/B07/acceptance"] = read_receipt(receipt.with_suffix(".json")).get("pid")
                    retained = remote_reservations(existing, host, stopped_host)
                    if retained.keys() & reserved.keys():
                        raise RuntimeError("The replacement CCI has started work still reserved by the previous CCI")
                    claimed = {**retained, **reserved}
                    record = {"status": "draining" if claimed else "drained", "host": existing["host"] if retained else host,
                              "acp": {key: acp[key] for key in ("host", "pid")}, "reserved": claimed,
                              "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                    if retained:
                        record["monitor_host"] = host
                        record["monitor_reservations"] = reserved
                    if stopped_host:
                        record["confirmed_stopped_host"] = stopped_host
                    atomic_json(path, record)
                    for job, pid in a4_workers(jobs):
                        if "--cci-primary-fold" not in command(pid):
                            release_waiter(job, pid)
                    if not claimed:
                        print("CCI benchmark workers have released their queue", flush=True)
                        return
        sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--confirmed-stopped-host", help="previous CCI hostname whose stop has been confirmed")
    args = parser.parse_args()
    payload = STORE / "payload"
    jobs = a4_jobs(payload)
    if args.check:
        print(old_workers(payload, jobs))
        for job, pid in a4_workers(jobs):
            print(f"{job.name} PID {pid}: {'waiting' if waiting_job(job, pid) and sleeping(pid) else 'active'}")
        return
    if args.confirmed_stopped_host:
        existing = read_receipt(STORE / "cci-acp2-drain.json")
        if (existing.get("status"), existing.get("host")) != ("draining", args.confirmed_stopped_host):
            parser.error("confirmed stopped host must match the pending CCI reservation")
        if args.confirmed_stopped_host == socket.gethostname():
            parser.error("a previous CCI host must differ from the current host")
    report = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=10)
    if len(report.splitlines()) != 1 or "H100" not in report:
        raise RuntimeError("Run this drain supervisor on the original one-H100 CCI node")
    descriptor = open_process(os.getpid())
    try:
        signal.pidfd_send_signal(descriptor, 0)
    finally:
        os.close(descriptor)
    with lock_file(STORE / ".cci-acp2-drain.lock") as owner:
        if owner is None:
            raise RuntimeError("The CCI drain supervisor is already running")
        print("Waiting for the two-H100 ACP preflight and the shared queue lock", flush=True)
        drain(payload, jobs, stopped_host=args.confirmed_stopped_host)


if __name__ == "__main__":
    main()
