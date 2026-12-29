"""Monitor CCI M07 and resume each stopped H100 trial at its available checkpoint."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from time import sleep

from acquire_share import atomic_json


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from biowm.evidence import equal_checkpoint, read_document


LANES = {1: ("B01", "B04", "B06", "B08"), 2: ("B02", "B03", "B05", "B07")}
FOLDS = tuple(range(1, 8))
INTERVAL = 30
MODULES = {"biowm.m07_h100", "biowm.m07_h100_resume"}
EVIDENCE_ERRORS = (OSError, RuntimeError, KeyError, ValueError, EOFError, pickle.UnpicklingError)


def command(pid):
    try:
        content = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except OSError:
        return []
    return os.fsdecode(content).rstrip("\0").split("\0") if content else []


def active_workers(output):
    workers = {}
    for process in Path("/proc").glob("[0-9]*"):
        args = command(process.name)
        if MODULES.isdisjoint(args) or "--output" not in args:
            continue
        try:
            run = Path(args[args.index("--output") + 1])
            method = args[args.index("--method") + 1]
        except (ValueError, IndexError):
            continue
        if run.parent == output:
            workers[int(process.name)] = {"method": method, "run": run.name}
    return workers


def coordinator(output, lane, methods):
    try:
        pid = int((output / f"cci-a1-h100-lane-{lane}.pid").read_text())
    except (OSError, ValueError):
        return None
    args = command(pid)
    if len(args) > 2 and Path(args[1]).name == "run_m07_h100.sh" and set(args[2:]).issubset(methods):
        return pid
    return None


def held_lock(output, methods):
    for method in methods:
        with (output / f".{method.lower()}-coordinator.lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    return False


def evidence_stamp(paths):
    stats = [path.stat() for path in paths]
    return tuple((item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns) for item in stats)


def check_replay_fold(primary, replay, method, fold, checked):
    documents = ("run-spec.json", "runtime-lock.json", f"fold-{fold}.json", f"fold-{fold}.metrics.json")
    weights = f"{method}.fold-{fold}.pt"
    key = method, fold
    try:
        paths = [folder / name for folder in (primary, replay) for name in (*documents, weights)]
        stamp = evidence_stamp(paths)
        if checked.get(key) == stamp:
            return None
        runtime = read_document(primary / "runtime-lock.json")
        if runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]:
            raise ValueError("The fold runtime does not identify an H100")
        difference = next((name for name in documents if (primary / name).read_bytes() != (replay / name).read_bytes()), None)
        if difference:
            raise ValueError(f"Replay differs in {difference}")
        if not equal_checkpoint(primary / weights, replay / weights):
            raise ValueError(f"Replay differs in {weights}")
        if evidence_stamp(paths) != stamp:
            raise ValueError("Fold artifacts changed during verification")
    except EVIDENCE_ERRORS as error:
        return str(error)
    checked[key] = stamp
    return None


def method_status(output, method, checked_folds):
    primary = output / f"a1-{method.lower()}-h100-v1"
    replay = primary.with_name(primary.name + "-replay")
    runs = (primary, replay)
    primary_folds, replay_folds = ({fold for fold in FOLDS if (run / f"fold-{fold}.metrics.json").is_file()
                                    and (run / f"{method}.fold-{fold}.pt").is_file()} for run in runs)
    errors = {fold: check_replay_fold(primary, replay, method, fold, checked_folds)
              for fold in sorted(primary_folds & replay_folds)}
    verified = [fold for fold, error in errors.items() if error is None]
    state = {"primary_folds": len(primary_folds), "replay_folds": len(replay_folds), "total_folds": len(FOLDS),
             "verified_replay_folds": verified, "replay_fold_errors": {fold: e for fold, e in errors.items() if e is not None},
             "status": "scored" if (primary / "summary.json").is_file() else "pending"}
    summaries = [run / "summary.json" for run in runs]
    if not all(path.is_file() for path in summaries):
        return state
    try:
        if verified != list(FOLDS):
            raise ValueError("The summaries exist but some replay folds failed verification or are missing")
        if summaries[0].read_bytes() != summaries[1].read_bytes():
            raise ValueError("Replay differs in summary.json")
        if set(read_document(summaries[0])["folds"]) != {str(fold) for fold in FOLDS}:
            raise ValueError("The summary must name all seven folds")
    except EVIDENCE_ERRORS as error:
        state["status"] = "verification_failed"
        state["verification_error"] = str(error)
    else:
        state["status"] = "h100_replay_verified"
    return state


def restart_lane(output, lane, pending):
    log = output / f"cci-a1-h100-lane-{lane}.log"
    with log.open("a", encoding="utf-8") as stream:
        worker = subprocess.Popen(["bash", str(PROJECT / "scripts/run_m07_h100.sh"), *pending], cwd=PROJECT,
                                  stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    (output / f"cci-a1-h100-lane-{lane}.pid").write_text(f"{worker.pid}\n", encoding="utf-8")
    return worker


def m07_b07_services(root):
    try:
        request = read_document(root / "cci-a1-b07-concurrent-replay.json")
    except FileNotFoundError:
        return []
    trials = {"primary": root / "a1-b07-h100-v1", "replay": root / "a1-b07-h100-v1-replay"}
    expected = ("independent_replay", len(FOLDS), trials["replay"].name)
    if (not isinstance(request, dict) or
            tuple(request.get(key) for key in ("lane", "planned_replay_folds", "root")) != expected):
        raise ValueError("Invalid M07 B07 parallel replay receipt")
    for directory in trials.values():
        for name, field in (("run-spec.json", "run_spec_sha256"), ("runtime-lock.json", "runtime_lock_sha256")):
            path = directory / name
            if path.is_file() and sha256(path.read_bytes()).hexdigest() != request.get(field):
                raise ValueError(f"M07 B07 receipt does not match {path}")
    services = []
    for phase, directory in trials.items():
        if not (directory / "summary.json").is_file():
            log = "cci-a1-b07-h100.log" if phase == "primary" else "cci-a1-b07-replay-h100.log"
            services.append((f"m07-b07-a1-{phase}",
                             ["bash", str(PROJECT / "scripts/run_m07_h100.sh"), "--b07-trial", phase],
                             directory / ".lock", root / log))
    return services


def watch_b07_trial(service, prior, workers, completed, *, once):
    _, arguments, lock, log = service
    try:
        with lock.open("r+") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        locked = False
    except BlockingIOError:
        locked = True
    else:
        locked = False
    active = [pid for pid, worker in workers.items()
              if (worker["method"], worker["run"]) == ("B07", lock.parent.name)]
    checkpoint = lock.parent / f".fold-{completed + 1}.B07.training.pt"
    try:
        stamp = checkpoint.stat().st_mtime_ns
    except FileNotFoundError:
        stamp = None
    progress = [completed, stamp]
    attempt = prior.get("last_recovery")
    idle = 0 if locked or active else min(prior.get("idle_polls", 0) + 1, 2)
    started = None
    if locked or active:
        status = "active"
    elif idle < 2 or once:
        status = "confirming_idle"
    elif attempt == progress:
        status = "resume_failed"
    else:
        with log.open("a", encoding="utf-8") as stream:
            started = subprocess.Popen(arguments, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        status, attempt, idle = "resuming", progress, 0
    return {"status": status, "idle_polls": idle, "worker_pids": active,
            "started_pid": started.pid if started else None, "last_recovery": attempt}, started


def watch(output, *, once=False):
    receipt = output / "A1.h100-watch.json"
    idle = dict.fromkeys(LANES, 0)
    try:
        saved = read_document(receipt)
        previous = saved.get("lanes", {})
        b07 = saved.get("parallel_b07", {})
        if not isinstance(b07, dict):
            b07 = {}
    except (OSError, ValueError, AttributeError):
        previous = {}
        b07 = {}
    last_recovery = {}
    for lane in LANES:
        prior = previous.get(str(lane), {}) if isinstance(previous, dict) else {}
        if isinstance(prior, dict) and isinstance(prior.get("last_recovery_folds"), dict):
            last_recovery[lane] = prior["last_recovery_folds"]
    checked, recovered = {}, {}
    while True:
        workers = active_workers(output)
        results, lanes = {}, {}
        b07_reserved = (output / "cci-a1-b07-concurrent-replay.json").is_file()
        b07_routes, b07_error = [], None
        try:
            b07_routes = m07_b07_services(output)
        except (OSError, ValueError) as error:
            b07_error = str(error)
        next_b07 = {}
        for lane, methods in LANES.items():
            states = {name: method_status(output, name, checked) for name in methods}
            results.update(states)
            pending = [name for name, item in states.items() if item["status"] in {"pending", "scored"}]
            ordinary = [name for name in pending if name != "B07" or not b07_reserved]
            pending_folds = {name: [states[name]["primary_folds"], states[name]["replay_folds"]] for name in ordinary}
            failed = [name for name, item in states.items() if item["status"] == "verification_failed"]
            active = {pid: info for pid, info in workers.items() if info["method"] in methods}
            pid = coordinator(output, lane, methods)
            locked = held_lock(output, methods)
            prior = recovered.get(lane)
            if prior is not None:
                prior.poll()
            idle[lane] = 0 if (pid or active or locked) else idle[lane] + 1
            if "B07" in pending and b07_reserved:
                for service in b07_routes:
                    phase = service[0].rsplit("-", 1)[1]
                    child = recovered.get(phase)
                    if child is not None:
                        child.poll()
                    field = "primary_folds" if phase == "primary" else "replay_folds"
                    next_b07[phase], child = watch_b07_trial(
                        service, b07.get(phase, {}), workers, states["B07"][field], once=once)
                    if child is not None:
                        recovered[phase] = child
            if not pending:
                status = "verification_failed" if failed else "verified"
            elif not ordinary:
                waiting = {state["status"] for state in next_b07.values()}
                status = "resume_failed" if b07_error or waiting == {"resume_failed"} else "active"
            elif idle[lane] == 0:
                status = "active"
            elif idle[lane] == 1 or once:
                status = "confirming_idle"
            elif pending_folds != last_recovery.get(lane):
                recovered[lane] = restart_lane(output, lane, ordinary)
                pid = recovered[lane].pid
                last_recovery[lane] = pending_folds
                idle[lane] = 0
                status = "resumed_from_completed_folds"
            else:
                status = "resume_failed"
            lanes[lane] = {"status": status, "coordinator_pid": pid, "worker_pids": active,
                           "pending_methods": pending, "verification_failed_methods": failed,
                           "recovery_attempts": int(pending_folds == last_recovery.get(lane)),
                           "last_recovery_folds": last_recovery.get(lane)}
        b07 = next_b07
        record = {"updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "pid": os.getpid(), "lanes": lanes, "methods": results,
                  "parallel_b07": b07, "parallel_b07_error": b07_error}
        atomic_json(receipt, record)
        if once:
            print(json.dumps(record, indent=2))
            return 0
        states = {item["status"] for item in lanes.values()}
        if states <= {"verified", "verification_failed", "resume_failed"}:
            return int(states != {"verified"})
        sleep(INTERVAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="write one status snapshot without restarting anything")
    parser.add_argument("--wait-lock", action="store_true", help="wait for the current watcher to release its lock")
    args = parser.parse_args()
    output = (PROJECT / "persistent/biowm-share/payload/runs/M07").resolve()
    with (output / ".cci-a1-h100-watch.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX if args.wait_lock else fcntl.LOCK_EX | fcntl.LOCK_NB)
        return watch(output, once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())
