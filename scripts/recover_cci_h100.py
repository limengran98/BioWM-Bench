"""Check or recover the CCI H100 watchers."""

import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

from stage_cci_followup_index import (JOBS as INDEX_JOBS, acp_index_pending, published_index, replay_key, replay_rows,
                                      shared_replay_files)
from watch_cci_acceptance import acceptance_jobs, read_receipt, verified
from watch_m07_h100 import active_workers as m07_active_workers, m07_b07_services
from watch_s09_remaining_h100 import METHODS as S09_A1_METHODS
from watch_s09_remaining_h100 import PAIRED_METHODS, fixed_b07_scheduled, pending_methods


PROJECT = Path(__file__).resolve().parents[1]
STORE = PROJECT / "persistent/biowm-share"
sys.path.insert(0, str(PROJECT))

from scripts.run_acp_h100 import HISTORICAL_PREFIX_SHA256, Case
from scripts.run_origin_a4_b07_h100 import CASES as ORIGIN_B07_CASES, queue_folder
from scripts.s08_a4_parallel_state import REPLAY_SERVICE, owner_identity

B07_A4_EXEC = {
    "m07-b07-a4-h100": ("scripts.run_m07_b07_a4", ()),
    "s02-b07-a4-followup-h100": ("scripts.run_s02_b07_a4_followup", ("--wait",)),
    **{f"{source.lower()}-a4-b07-followup-h100": ("scripts.run_origin_a4_b07_h100", ("--source", source))
       for source in ORIGIN_B07_CASES},
}
B07_A4_RECOVERY_NAMES = {*B07_A4_EXEC, "cci-s06-b07-a4-followup-h100"}
S08_A4_FOLD_VERIFIERS = {fold: f"s08-a4-b07-fold-{fold}-verify" for fold in ("1", "2")}
S08_A4_RECOVERY_SERVICES = {"s08-a4-cci", *S08_A4_FOLD_VERIFIERS.values()}
S08_A4_RECOVERY_FILES = ("scripts/run_s08_a4.py", "scripts/summarize_s08_a4.py")
S08_A4_SUMMARY_SERVICE = "s08-a4-complete-summary"
CCI_WATCHED_SERVICES = {"h100-live-progress", *B07_A4_RECOVERY_NAMES,
                        *S08_A4_RECOVERY_SERVICES, S08_A4_SUMMARY_SERVICE, REPLAY_SERVICE}


def lock_held(path):
    if not path.is_file():
        return False
    with path.open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def local_process(pid_path, arguments):
    try:
        pid = int(pid_path.read_text())
        args = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return None
    return pid if all(os.fsencode(item) in args for item in arguments) else None


def service_process(name, pid_path, command):
    arguments = command[command.index("-m"):] if command[0] == "env" and "-m" in command else command[1:]
    pid = local_process(pid_path, arguments)
    if pid is None and name == REPLAY_SERVICE:
        return local_process(pid_path.with_suffix(".worker.pid"), (*arguments, "--worker"))
    if name in {"m07-b07-a1-primary", "m07-b07-a1-replay"}:
        root = pid_path.parent / "payload/runs/M07"
        run = "a1-b07-h100-v1" + ("-replay" if name.endswith("-replay") else "")
        active = sorted(worker for worker, info in m07_active_workers(root).items()
                        if (info["method"], info["run"]) == ("B07", run))
        if len(active) > 1:
            raise RuntimeError(f"{name} has multiple active workers: {active}")
        if active:
            return active[0]
    if pid is not None or name not in B07_A4_EXEC:
        return pid
    # These Bash launchers exec the Python scorer in place, keeping their original PID.
    module, options = B07_A4_EXEC[name]
    return local_process(pid_path, ("-m", module, "--payload", str(pid_path.parent / "payload"), *options))


def service_workdir(name):
    if name not in S08_A4_RECOVERY_SERVICES:
        return PROJECT
    root = STORE / "runtime-overlays/s08-a4-acquisition-resume"
    manifest = root / "release.json"
    if not manifest.is_file():
        return PROJECT
    hashes = read_receipt(manifest).get("files", {})
    if set(hashes) != set(S08_A4_RECOVERY_FILES) or any(
            sha256((root / file).read_bytes()).hexdigest() != hashes[file] for file in S08_A4_RECOVERY_FILES):
        raise RuntimeError(f"Invalid S08 A4 recovery overlay at {root}")
    if (root / "biowm").resolve() != (PROJECT / "biowm").resolve():
        raise RuntimeError(f"S08 A4 recovery overlay at {root} must reference the project model code")
    return root


def check_host():
    status = STORE / "acp4-status.json"
    if status.is_file() and json.loads(status.read_text()).get("host") == socket.gethostname():
        raise RuntimeError("Use this recovery command on the CCI node")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=10)
    if not any("H100" in name for name in gpu.splitlines()):
        raise RuntimeError("The CCI recovery command requires a visible H100")
    print(f"CCI {socket.gethostname()}: {', '.join(gpu.splitlines())}", flush=True)


def supervise(name, command, lock, log, check):
    pid_path = STORE / f"{name}.pid"
    pid = service_process(name, pid_path, command)
    if lock_held(lock) or pid is not None:
        print(f"{name}: held by existing writer" + (f" (PID {pid})" if pid else ""), flush=True)
        return
    if check:
        print(f"{name}: available to recover", flush=True)
        return

    with log.open("a", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=service_workdir(name),
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    pending = pid_path.with_suffix(".tmp")
    pending.write_text(f"{process.pid}\n", encoding="utf-8")
    pending.replace(pid_path)
    deadline = monotonic() + 20
    while not lock_held(lock):
        code = process.poll()
        if code is not None:
            if code:
                raise RuntimeError(f"{name} exited {code}; inspect {log}")
            print(f"{name}: no remaining work", flush=True)
            return
        if monotonic() >= deadline:
            raise RuntimeError(f"{name} is starting (PID {process.pid}); inspect {log}")
        sleep(0.25)
    print(f"{name}: started (PID {process.pid})", flush=True)


def m07_a4_pending(root):
    if not (root / "status.json").is_file():
        return False
    for method in ("B05", "B06"):
        try:
            proof = json.loads((root / method / "verification.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return True
        if (not isinstance(proof, dict) or
                (proof.get("source"), proof.get("task"), proof.get("method"), proof.get("status")) !=
                ("M07", "A4", method, "h100_observation_update_replays_verified") or
                not isinstance(proof.get("folds"), dict) or set(proof["folds"]) != set("1234567")):
            return True
    return False


def a4_pending(runs, methods, fold_count):
    folds = {str(fold) for fold in range(1, fold_count + 1)}
    for source, planned in methods.items():
        for method in planned:
            proof_file = runs / source / f"a4-{method.lower()}-verification.json"
            try:
                proof = json.loads(proof_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return True
            if (not isinstance(proof, dict) or tuple(proof.get(key) for key in ("source", "task", "method", "status"))
                    != (source, "A4", method, "h100_observation_update_replays_verified")
                    or not isinstance(proof.get("folds"), dict) or set(proof["folds"]) != folds):
                return True
    return False


def recovery_services(python):
    s09 = STORE / "payload/pilot-runs/S09"
    m07_a4 = STORE / "payload/pilot-runs/M07/a4-followup-h100-v1"
    m07 = STORE / "payload/runs/M07"
    base = [python, "-B", "-u"]
    watch_s09 = [*base, str(PROJECT / "scripts/watch_s09_remaining_h100.py")]
    services = [
        ("h100-live-progress", [*base, str(PROJECT / "scripts/watch_h100_progress.py")],
         STORE / ".h100-live-progress.lock", STORE / "h100-live-progress.log"),
    ]
    if pending_methods(s09, "A1", S09_A1_METHODS):
        services.append(("s09-h100-watch", watch_s09, s09 / ".a1-remaining-h100-watch.lock",
                         STORE / "s09-h100-coordinator-watch.log"))
    try:
        services.extend(m07_b07_services(m07))
    except (OSError, ValueError) as error:
        print(f"M07 B07 parallel recovery requires review: {error}", flush=True)
    services.append(("m07-h100-watch", [*base, str(PROJECT / "scripts/watch_m07_h100.py")],
                     m07 / ".cci-a1-h100-watch.lock", STORE / "m07-h100-watch.log"))
    fixed = fixed_b07_scheduled(s09)
    if (STORE / "s09-a3-h100.pid").is_file() and (not fixed or pending_methods(s09, "A3", PAIRED_METHODS)):
        services.append(("s09-a3-h100-watch", [*watch_s09, "--paired"],
                         s09 / ".a3-paired-h100-watch.lock", STORE / "s09-a3-h100-watch.log"))
    if fixed and pending_methods(s09, "A3", ("B07",), fixed=True):
        services.append(("s09-a3-fixed-b07-h100-watch", [*watch_s09, "--fixed-b07"],
                         s09 / ".a3-paired-fixed-h100-watch.lock", STORE / "s09-a3-fixed-b07-h100-watch.log"))
    if m07_a4_pending(m07_a4):
        services.append(("m07-a4-h100-followup", ["bash", str(PROJECT / "scripts/run_m07_a4_followup_h100.sh")],
                         m07_a4 / ".lock", m07_a4.parent / "cci-a4-followup-h100.log"))
    m07_b07_a4 = m07_a4 / "B07"
    if (m07_b07_a4 / "request.json").is_file() and a4_pending(STORE / "payload/runs", {"M07": ("B07",)}, 7):
        services.append(("m07-b07-a4-h100", ["bash", str(PROJECT / "scripts/run_m07_a4_followup_h100.sh"), "--b07"],
                         m07_b07_a4 / ".lock", m07_a4.parent / "cci-b07-a4-followup-h100.log"))
    b08_a4 = m07_a4.with_name("a4-b08-matched-noise-v1")
    if (b08_a4 / "primary/fold-1.json").is_file() and not all(
            (b08_a4 / lane / f"fold-{fold}.json").is_file()
            for lane in ("primary", "replay") for fold in range(1, 8)):
        services.append(("m07-b08-a4-h100", ["bash", str(PROJECT / "scripts/run_m07_b08_a4_h100.sh")],
                         b08_a4 / ".coordinator.lock", b08_a4 / "cci-remaining-folds.log"))
    payload = STORE / "payload"
    s02_a4 = payload / "pilot-runs/S02/a4-b07-followup-h100-v1"
    if (s02_a4 / "status.json").is_file() and a4_pending(payload / "runs", {"S02": ("B07",)}, 5):
        services.append(("s02-b07-a4-followup-h100",
                         ["bash", str(PROJECT / "scripts/run_s02_a4_followup_h100.sh"), "--b07", "--wait"],
                         s02_a4 / ".lock", s02_a4.parent / "cci-a4-b07-followup-h100.log"))
    grouped = STORE / "cci-grouped-a4-followup-h100"
    grouped_methods = {"S06": ("B01", "B02", "B03", "B04", "B05", "B08"),
                       "S07": ("B01", "B02", "B03", "B04", "B05", "B07", "B08")}
    if grouped.with_suffix(".pid").is_file() and a4_pending(payload / "runs", grouped_methods, 4):
        services.append((grouped.name, ["bash", str(PROJECT / "scripts/run_grouped_a4_followup_h100.sh")],
                         grouped.with_suffix(".lock"), grouped.with_suffix(".log")))
    s06_b07 = STORE / "cci-s06-b07-a4-followup-h100"
    if s06_b07.with_suffix(".pid").is_file() and a4_pending(payload / "runs", {"S06": ("B07",)}, 4):
        services.append((s06_b07.name, ["bash", str(PROJECT / "scripts/run_grouped_a4_followup_h100.sh"),
                                       "--wait-for-s06-b07"],
                         s06_b07.with_suffix(".lock"), s06_b07.with_suffix(".log")))
    m01 = payload / "pilot-runs/M01/cci-a4-origin-frame-h100"
    origin_methods = ("persistence", "B01", "B02", "B03", "B04", "B05", "B06", "B08")
    if m01.with_suffix(".pid").is_file() and a4_pending(payload / "runs", {"M01": origin_methods}, 6):
        services.append(("m01-a4-origin-frame-h100", ["bash", str(PROJECT / "scripts/run_m01_a4_h100.sh")],
                         m01.with_suffix(".lock"), m01.with_suffix(".log")))
    m01_b07 = m01.with_name("cci-a4-origin-frame-b07-h100")
    if m01_b07.with_suffix(".pid").is_file() and a4_pending(payload / "runs", {"M01": ("B07",)}, 6):
        services.append(("m01-a4-origin-frame-b07-h100", ["bash", str(PROJECT / "scripts/run_m01_a4_h100.sh"), "--b07"],
                         m01_b07.with_suffix(".lock"), m01_b07.with_suffix(".log")))
    m02 = payload / "pilot-runs/M02/cci-a4-origin-frame-h100"
    if m02.with_suffix(".pid").is_file() and a4_pending(payload / "runs", {"M02": origin_methods}, 6):
        services.append(("m02-a4-origin-frame-h100", ["bash", str(PROJECT / "scripts/run_m02_a4_h100.sh")],
                         m02.with_suffix(".lock"), m02.with_suffix(".log")))
    for source in ("S01", "S05"):
        run = payload / "pilot-runs" / source / "cci-a4-origin-frame-h100"
        if run.with_suffix(".pid").is_file() and a4_pending(payload / "runs", {source: origin_methods}, 2):
            name = source.lower()
            services.append((f"{name}-a4-origin-frame-h100", ["bash", str(PROJECT / f"scripts/run_{name}_a4_h100.sh")],
                             run.with_suffix(".lock"), run.with_suffix(".log")))
    for source, (_, count) in ORIGIN_B07_CASES.items():
        queue = queue_folder(payload, source)
        if (queue / "request.json").is_file() and a4_pending(payload / "runs", {source: ("B07",)}, count):
            services.append((f"{source.lower()}-a4-b07-followup-h100",
                             ["bash", str(PROJECT / "scripts/run_origin_a4_b07_h100.sh"), "--source", source],
                             queue / ".lock", queue / "cci.log"))
    try:
        accepted_jobs = acceptance_jobs(payload)
    except (OSError, ValueError, AttributeError, TypeError):
        # Let the acceptance service report malformed evidence independently of the other services.
        accepted_jobs = None
    if accepted_jobs is None or any(not accepted for _, accepted, _ in accepted_jobs.values()):
        services.append(("cci-followup-acceptance", [*base, str(PROJECT / "scripts/watch_cci_acceptance.py"),
                         "--payload", str(payload)], payload / "runs/cci-followup-acceptance.lock",
                         STORE / "cci-followup-acceptance.log"))
    try:
        _, public = published_index(payload)
        index_pending = (accepted_jobs is None
                         or any(name in accepted_jobs and replay_key(name) not in public for name in INDEX_JOBS)
                         or acp_index_pending(payload)
                         or bool(replay_rows(shared_replay_files(payload).values()) - public))
    except (OSError, ValueError, KeyError, TypeError):
        index_pending = True
    if index_pending:
        services.append(("cci-followup-index", [*base, str(PROJECT / "scripts/stage_cci_followup_index.py"),
                         "--payload", str(payload)], payload / "runs/cci-followup-index/.lock",
                         STORE / "cci-followup-index.log"))
    s08_b07 = Case("S08", "a1-nuclear-prefix", "B07")
    destination = s08_b07.directory(payload / "runs", "replay")
    shard = s08_b07.directory(STORE / "acp4-folds", "replay") / "fold-1"
    if not (destination / "summary.json").is_file():
        spec = read_receipt(shard / "run-spec.json")
        acp4 = read_receipt(STORE / "acp4-status.json")
        if (spec.get("source_code_sha256", {}).get("grouped_prefix.py") == HISTORICAL_PREFIX_SHA256
                and (acp4.get("status") == "running" or (shard / "summary.json").is_file()
                     or (destination / "B07.fold-1.metrics.json").is_file())):
            services.append(("s08-b07-final-recovery",
                             [*base, "-m", "scripts.run_acp_h100", "--recover-historical", "S08/B07/replay/1"],
                             STORE / ".acp4-recover-historical.lock", STORE / "s08-b07-final-recovery.log"))
    s08 = payload / "pilot-runs/S08"
    s08_environment = ["env", f"PYTHONPATH={STORE / 'runtime-overlays/trajectory'}:{PROJECT}",
                       "CUBLAS_WORKSPACE_CONFIG=:4096:8", "PYTHONHASHSEED=0", "OPENBLAS_NUM_THREADS=1",
                       "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1"]
    s08_a4 = s08 / "a4-preorigin-reveal-h100-v1"
    request = read_receipt(s08_a4 / "request.json")
    if (request.get("source"), request.get("task"), request.get("variant")) == (
            "S08", "A4", "nuclear_fluorescence_preorigin_reveal"):
        methods = request.get("methods", [])
        supported = {f"B{number:02d}" for number in range(1, 9)}
        if (not isinstance(methods, list) or not methods or any(
                not isinstance(method, str) or method not in supported for method in methods)):
            raise ValueError("Invalid CCI S08 A4 method request")
        pending = [arg for method in methods
                   if not verified(s08_a4 / method / "verification.json", "S08", "A4", method,
                                   "h100_candidate_replays_verified", "12")
                   for arg in ("--method", method)]
        if pending:
            services.append(("s08-a4-cci", [*s08_environment, *base, "-m", "scripts.run_s08_a4", "--payload",
                                            str(payload), "--wait", *pending], s08_a4 / ".lock", STORE / "s08-a4-cci.log"))
        parallel_stage = s08_a4 / "B07/ready-folds"
        try:
            parallel_request = read_receipt(parallel_stage / "parallel-replay-request.json")
        except (OSError, ValueError):
            parallel_request = {}
        if (parallel_request.get("host") == socket.gethostname() and "B07" in pending
                and not (parallel_stage / "replay/fold-1.json").exists()):
            owner = owner_identity(payload, parallel_stage)
            if owner == (parallel_request.get("owner_pid"), parallel_request.get("owner_start_ticks")):
                services.append((REPLAY_SERVICE, [*s08_environment, *base, "-m", "scripts.run_s08_a4_b07_parallel",
                                                 "--payload", str(payload)],
                                 parallel_stage / ".parallel-replay-fold-1.lock", STORE / f"{REPLAY_SERVICE}.log"))
        audits = STORE / "benchmark-analysis/cci-recovery"
        audit = audits / "s08-a4-frozen-cohort-20261205.json"
        summary_path = s08_a4 / "paired-summary.json"
        publication = s08_a4 / "publication-staging"
        try:
            summary = read_receipt(summary_path)
        except (OSError, ValueError):
            summary = {}
        if (any(summary.get(key) != request[key] for key in ("source", "task", "variant"))
                or summary.get("requested_methods") != methods or summary.get("awaiting_independent_replay") != []
                or not isinstance(summary.get("verified_methods"), dict)
                or set(summary["verified_methods"]) != set(methods)
                or not (publication / "manifest.json").is_file()):
            name = S08_A4_SUMMARY_SERVICE
            services.append((name, [
                *s08_environment, *base, "-m", "scripts.summarize_s08_a4", "--payload", str(payload),
                "--cohort-audit", str(audit), "--wait-for-complete", "--output", str(summary_path),
                "--publication-template", str(PROJECT / "docs/s08-a4-origin-frame.md"),
                "--publication-output", str(publication),
            ], summary_path.with_suffix(".lock"), STORE / f"{name}.log"))
        if "B07" in methods:
            for fold, name in S08_A4_FOLD_VERIFIERS.items():
                receipt = audits / f"s08-a4-b07-fold-{fold}-verification.json"
                if not receipt.is_file():
                    services.append((name, [
                        *s08_environment, *base, "-m", "scripts.summarize_s08_a4", "--payload", str(payload),
                        "--cohort-audit", str(audit),
                        "--staged-b07-fold", fold, "--wait-for-staged", "--output", str(receipt),
                    ], receipt.with_suffix(".lock"), STORE / f"{name}.log"))
    candidate_runs = (
        ("B", "b-ste1-to-beas2b-observed-prefix-h100-v1", "ste1_to_beas2b_same_stimulus_prefix",
         "scripts.run_s08_background_transfer"),
        ("C", "c-two-acquisition-feedback-h100-v1", "same_stimulus_ordered_acquisition_feedback",
         "scripts.run_s08_feedback"),
    )
    for task, run_name, variant, module in candidate_runs:
        service = f"s08-{task.lower()}-cci"
        if not (STORE / f"{service}.pid").is_file():
            continue
        folder = s08 / run_name
        protocol = folder / "run-spec.json"
        plan = read_receipt(protocol)
        if (plan.get("source"), plan.get("task"), plan.get("method"), plan.get("variant")) != (
                "S08", task, "B01", variant):
            raise ValueError(f"Invalid CCI S08 {task} candidate plan")
        proof = read_receipt(folder / "verification.json")
        complete = (proof.get("status") == "h100_candidate_replays_verified"
                    and proof.get("run_spec_sha256") == sha256(protocol.read_bytes()).hexdigest()
                    and all((folder / f"{lane}.json").is_file() and proof.get("lane_sha256", {}).get(lane)
                            == sha256((folder / f"{lane}.json").read_bytes()).hexdigest()
                            for lane in ("primary", "replay")))
        if not complete:
            services.append((service, [*s08_environment, *base, "-m", module, "--payload", str(payload)],
                             folder / ".queue.lock", STORE / f"{service}.log"))
    handoff = read_receipt(STORE / "cci-acp2-drain.json")
    if handoff.get("status") in {"draining", "drained"}:
        moved = {*B07_A4_RECOVERY_NAMES, "m07-h100-watch", "m07-b07-a1-primary", "m07-b07-a1-replay"}
        services = [service for service in services if service[0] not in moved]
    if CCI_WATCHED_SERVICES.intersection(name for name, *_ in services):
        services.append(("cci-a4-watch", [*base, str(PROJECT / "scripts/watch_cci_a4_h100.py")],
                         STORE / ".cci-a4-watch.lock", STORE / "cci-a4-watch.log"))
    return services


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report lock and GPU state without starting services")
    args = parser.parse_args()

    check_host()
    python = os.environ.get("BIOWM_BASE_PYTHON", str(PROJECT / "../miniconda3/envs/ops-reporter/bin/python"))
    failures = []
    with ExitStack() as stack:
        if not args.check:
            recovery = stack.enter_context((STORE / ".cci-recovery.lock").open("a"))
            fcntl.flock(recovery.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for service in recovery_services(python):
            try:
                supervise(*service, args.check)
            except (OSError, RuntimeError) as error:
                failures.append(str(error))
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
