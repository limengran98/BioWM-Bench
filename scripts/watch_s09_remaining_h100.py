"""Resume a CCI S09 H100 queue if its coordinator exits before verification."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import sleep

from acquire_share import atomic_json


PROJECT = Path(__file__).resolve().parents[1]
METHODS = ("B02", "B06", "B07", "B08")
PAIRED_METHODS = ("B03", "B05")
POLL_SECONDS = 30


def fixed_b07_scheduled(output):
    return ((output / "A3.B07-fixed-h100-requested").is_file() or
            (output / "a3-knot-b07-h100-v1/run-spec.json").is_file())


def fixed_b07_published(output, replay_receipt):
    path = output.parents[1] / "runs/S09/a3-b07-fixed-acceptance.json"
    try:
        formal = json.loads(path.read_text(encoding="utf-8"))
        replay_sha = sha256(replay_receipt.read_bytes()).hexdigest()
    except (OSError, ValueError):
        return False
    return isinstance(formal, dict) and (
        formal.get("source"), formal.get("task"), formal.get("method"), formal.get("status"),
        formal.get("method_receipt_sha256")) == ("S09", "A3", "B07", "h100_paired_adapter_verified", replay_sha)


def pending_methods(output, task, methods, *, fixed=False):
    pending = []
    for method in methods:
        suffix = "-fixed" if fixed else ""
        receipt = output / f"{task}.{method}{suffix}-h100-verification.json"
        try:
            record = json.loads(receipt.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            record = {}
        if (not isinstance(record, dict) or
                (record.get("source"), record.get("task"), record.get("status")) !=
                ("S09", task, "h100_replay_verified") or
                ([record["method"]] if "method" in record else record.get("methods")) != [method] or
                not isinstance(record.get("folds"), dict) or set(record["folds"]) != {"1", "2", "3"}
                or (fixed and not fixed_b07_published(output, receipt))):
            pending.append(method)
    return pending


def holds_lock(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def active_workers(output, stem, methods, modules):
    folders = {output / f"{stem}-{method.lower()}-h100-v1{suffix}"
               for method in methods for suffix in ("", "-replay")}
    workers = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().decode(errors="surrogateescape").split("\0")
            if ("-m" not in args or args[args.index("-m") + 1] not in modules or
                    "--output" not in args):
                continue
            folder = Path(args[args.index("--output") + 1])
            folder = ((proc / "cwd") / folder).resolve() if not folder.is_absolute() else folder.resolve()
        except (OSError, IndexError):
            continue
        if folder in folders:
            workers.append(int(proc.name))
    return sorted(workers)


def coordinator_matches(pid, launcher):
    if type(pid) is not int or pid < 1:
        return False
    try:
        command = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return os.fsencode(launcher) in command


def watch(project, output, resume_log, *, paired=False, fixed=False):
    if fixed:
        task, suffix, run_stem, methods = "A3", "paired-fixed", "a3-knot", ("B07",)
        launcher = project / "scripts/run_s09_paired_fixed_b07_h100.sh"
        modules = ("biowm.s09_a3_fixed_h100",)
    elif paired:
        task, suffix, run_stem, methods = "A3", "paired", "a3-paired", PAIRED_METHODS
        if (output / "A3.B07-h100-requested").is_file() and not fixed_b07_scheduled(output):
            methods += ("B07",)
        launcher = project / "scripts/run_s09_paired_h100.sh"
        modules = ("biowm.s09_paired_models",)
    else:
        task, suffix, run_stem, methods = "A1", "remaining", "a1", METHODS
        launcher = project / "scripts/run_s09_remaining_h100.sh"
        modules = ("biowm.s09_h100", "biowm.s09_h100_resume")
    stem = f"{task.lower()}-{suffix}"
    coordinator_stem = "a3-paired" if fixed else stem
    receipt = output / f"{task}.{suffix}-h100-watch.json"
    idle_samples = 0
    with (output / f".{stem}-h100-watch.lock").open("a") as monitor:
        fcntl.flock(monitor.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            previous_pid = json.loads(receipt.read_text(encoding="utf-8")).get("coordinator_pid")
        except (OSError, ValueError, AttributeError):
            previous_pid = None
        recovery_pid = previous_pid if coordinator_matches(previous_pid, launcher) else None
        coordinator = None
        while True:
            pending = pending_methods(output, task, methods, fixed=fixed)
            locked = holds_lock(output / f".{coordinator_stem}-h100-coordinator.lock")
            if fixed:
                locked = locked or holds_lock(output / ".formal-a3-publish.lock")
            workers = active_workers(output, run_stem, methods, modules)
            exit_code = coordinator.poll() if coordinator is not None else None
            recovering = (exit_code is None if coordinator is not None else
                          coordinator_matches(recovery_pid, launcher))

            def report(status, **extra):
                atomic_json(receipt, {
                    "status": status, "pid": os.getpid(),
                    "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "pending_methods": pending, "coordinator_holds_lock": locked, "worker_pids": workers,
                    "coordinator_pid": recovery_pid if recovering else None,
                    **extra,
                })

            if not pending:
                report("all_verified")
                return 0

            active = locked or workers or recovering
            idle_samples = 0 if active else idle_samples + 1
            if idle_samples < 2:
                report("active" if active else "confirming_idle")
            elif recovery_pid is not None:
                report("resume_failed", coordinator_exit_code=exit_code)
                return 1
            else:
                with resume_log.open("a", encoding="utf-8") as stream:
                    coordinator = subprocess.Popen(
                        ["bash", str(launcher), *(pending if paired else ())], cwd=project, stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                    )
                recovery_pid = coordinator.pid
                recovering = True
                idle_samples = 0
                report("resuming_from_completed_folds")
            sleep(POLL_SECONDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paired", action="store_true", help="observe the scheduled A3 paired models")
    mode.add_argument("--fixed-b07", action="store_true", help="observe the fixed-grid A3 B07 run")
    args = parser.parse_args()
    store = PROJECT / "persistent/biowm-share"
    log = ("s09-a3-fixed-b07-coordinator.log" if args.fixed_b07 else
           "s09-a3-h100-coordinator.log" if args.paired else "s09-h100-coordinator-resume.log")
    raise SystemExit(watch(PROJECT, (store / "payload/pilot-runs/S09").resolve(), store / log,
                           paired=args.paired, fixed=args.fixed_b07))
