#!/usr/bin/env python3
"""Run independent BioWM A1 folds on four H100s and reconcile their evidence."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
from statistics import mean
import subprocess
import sys
import time

from biowm.acp_coordination import active_allocation, fresh_record, write_status_record
from biowm.evidence import equal_checkpoint, read_document
from scripts.acp_scoring_progress import window_counts


PROJECT = Path(__file__).resolve().parents[1]
STORE = PROJECT / "persistent" / "biowm-share"
CASES = (
    ("S02", "a1-binary", "B07"),
    ("S04", "a1-optofgfr", "B07"),
    ("S05", "a1-prefix", "B07"),
    ("S06", "a1-figure3", "B07"),
    ("M02", "a1-moma", "B07"),
    ("S01", "a1-prefix", "B07"),
    ("S08", "a1-nuclear-prefix", "B06"),
    ("S08", "a1-nuclear-prefix", "B07"),
    ("S08", "a1-nuclear-prefix", "B08"),
)
FILES = (".metrics.json", ".pt")
PHASES = ("primary", "replay")
BINDING_FIELDS = ("run-spec.json", "runtime-lock.json")
LEGACY_FOLD = re.compile(r" fold (\d+) fitting ")
MAX_ATTEMPTS = 2
HISTORICAL_PREFIX_SHA256 = "8ac5b4bf60acdcd56954f350743a44a7a68907e523cc56e72786c8669e75d51a"


@dataclass(frozen=True)
class Case:
    source: str
    stem: str
    method: str

    @property
    def name(self):
        return f"{self.stem}-{self.method}-h100-v1"

    @property
    def score_key(self):
        return "within_replicate_macro_nmae" if self.source == "S02" else "fold_nmae"

    def directory(self, runs, phase):
        return runs / self.source / (self.name + ("-replay" if phase == "replay" else ""))

    def baseline(self, runs):
        return runs / self.source / f"{self.stem}-v1"


@dataclass(frozen=True)
class Fold:
    case: Case
    phase: str
    number: int
    windows: int

    @property
    def name(self):
        return f"{self.case.source}/{self.case.method}/{self.phase}/{self.number}"

    @property
    def artifacts(self):
        return tuple(f"{self.case.method}.fold-{self.number}{suffix}" for suffix in FILES)

    def staging(self, root):
        return self.case.directory(root, self.phase) / f"fold-{self.number}"

    def has_artifacts(self, path):
        return all((path / name).is_file() and (path / name).stat().st_size for name in self.artifacts)


@dataclass
class Plan:
    payload: Path
    folds: list[Fold] = field(init=False)

    def __post_init__(self):
        self.folds = []
        for values in CASES:
            case = Case(*values)
            baseline = case.baseline(self.runs)
            fixed = read_document(baseline / "run-spec.json")
            if fixed["source"] != case.source or fixed["task"] != "A1":
                raise ValueError(f"Wrong frozen baseline for {case.source}")
            manifest = self.payload / "data" / "manifests" / f"{case.source}.json"
            receipt = read_document(manifest)
            if receipt["acquisition_status"] != "acquired":
                raise ValueError(f"{manifest} does not contain an acquired source")
            for archived in receipt["files"]:
                path = self.payload / archived["path"]
                if not path.is_file() or path.stat().st_size != archived["bytes"]:
                    raise ValueError(f"Missing or undersized archived input: {path}")
            sizes = window_counts(fixed)
            ids = sorted(map(int, fixed["splits"]))
            if ids != list(range(1, len(ids) + 1)) or not ids:
                raise ValueError(f"Unexpected fold labels in {baseline}")
            for number in ids:
                if case.source != "S02":
                    assignment = read_document(baseline / f"fold-{number}.json")
                    if assignment["fold"] != number:
                        raise ValueError(f"Wrong frozen fold label in {baseline}")
                split = fixed["splits"][str(number)]
                windows = sum(sizes[key] for key, role in split.items() if role == "train")
                if windows <= 0:
                    raise ValueError(f"No training windows for {case.source} fold {number}")
                self.folds.extend(Fold(case, phase, number, windows) for phase in PHASES)

    @property
    def runs(self):
        return self.payload / "runs"

    @property
    def cases(self):
        return tuple(dict.fromkeys(fold.case for fold in self.folds))

    def directory(self, fold):
        return fold.case.directory(self.runs, fold.phase)

    def missing(self):
        return [fold for fold in self.folds if not fold.has_artifacts(self.directory(fold))]


@contextmanager
def lock_file(path, *, blocking=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield None
        else:
            yield stream


@contextmanager
def claim_allocation(store):
    reservation = store / ".acp4-coordinator"
    try:
        reservation.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"ACP coordinator directory already exists: {reservation}") from error
    try:
        yield
    finally:
        reservation.rmdir()


def copy_atomic(source, destination):
    temporary = destination.with_name(destination.name + ".acp-tmp")
    with source.open("rb") as original, temporary.open("wb") as copy:
        shutil.copyfileobj(original, copy)
        copy.flush()
        os.fsync(copy.fileno())
    temporary.replace(destination)


def verify_fold(fold, directory):
    metrics, checkpoint = (directory / name for name in fold.artifacts)
    data = read_document(metrics)
    score = data[fold.case.score_key]
    if data["fold"] != fold.number or set(score) != {fold.case.method} or not math.isfinite(score[fold.case.method]):
        raise ValueError(f"Invalid metrics for {fold.name}")
    method = fold.case.method
    source = fold.case.source
    split = read_document(directory / "run-spec.json")["splits"][str(fold.number)]
    held_out = {name for name, role in split.items() if role == "test"}
    if source == "S02":
        groups = data["field_scores"]
        errors = [row["nmae"] for row in groups.values()]
    elif source == "S05":
        groups = data["well_scores"]
        errors = [row[method]["normalized_mae"] for row in data["acquisition_scores"].values()]
    else:
        groups = data["condition_replicate_scores" if source == "S01" else "acquisition_scores"]
        errors = [row["methods"][method]["normalized_mae"] for row in groups.values()]
    if set(groups) != held_out or not errors or score[method] != mean(errors):
        raise ValueError(f"Frozen holdout or score aggregation mismatch for {fold.name}")
    import torch

    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (model["method"], model["fold"]) != (fold.case.method, fold.number) or not model["state_dict"]:
        raise ValueError(f"Invalid checkpoint for {fold.name}")
    if not all(torch.isfinite(tensor).all().item() for tensor in model["state_dict"].values()):
        raise ValueError(f"Nonfinite checkpoint tensor for {fold.name}")
    if model["feature_center"] != data["train_center"] or model["feature_scale"] != data["train_scale"]:
        raise ValueError(f"Checkpoint normalization mismatch for {fold.name}")
    return score


def equal_file(source, destination):
    return equal_checkpoint(source, destination) if source.suffix == ".pt" else read_document(source) == read_document(destination)


def frozen_source_file(name, digest, store):
    if Path(name).name != name or Path(name).suffix != ".py":
        raise ValueError(f"Invalid frozen source filename: {name}")
    current = PROJECT / "biowm" / name
    if sha256(current.read_bytes()).hexdigest() == digest:
        return current
    if (name, digest) == ("grouped_prefix.py", HISTORICAL_PREFIX_SHA256):
        historical = store / "runtime-source/acp-a1-0600f92" / name
        if historical.is_file() and sha256(historical.read_bytes()).hexdigest() == digest:
            return historical
    raise ValueError(f"Frozen source fingerprint mismatch for {name}")


def promote(fold, shard, destination, primary, baseline, *, store=STORE):
    score = verify_fold(fold, shard)
    spec = read_document(shard / "run-spec.json")
    fixed = read_document(baseline / "run-spec.json")
    runtime = read_document(shard / "runtime-lock.json")
    if (spec["baseline_protocol_sha256"] != sha256((baseline / "run-spec.json").read_bytes()).hexdigest()
            or spec["splits"] != fixed["splits"] or spec["methods"] != [fold.case.method]
            or spec["source"] != fold.case.source or spec["task"] != "A1"):
        raise ValueError(f"Frozen protocol mismatch for {fold.name}")
    if (runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]
            or not runtime["deterministic_algorithms"] or runtime["cuda"]["allow_tf32"]):
        raise ValueError(f"Staged fold lacks the deterministic H100 runtime: {fold.name}")
    source_hashes = spec["source_code_sha256"]
    if not source_hashes:
        raise ValueError(f"Missing frozen source fingerprints for {fold.name}")
    for name, digest in source_hashes.items():
        frozen_source_file(name, digest, store)
    expected = {"source": spec["source"], "task": spec["task"], "variant": spec["variant"],
                "folds": {str(fold.number): score}}
    if read_document(shard / "summary.json") != expected:
        raise ValueError(f"Invalid staged summary for {fold.name}")
    metadata_names = list(BINDING_FIELDS)
    if fold.case.source != "S02":
        filename = f"fold-{fold.number}.json"
        if not equal_file(shard / filename, baseline / filename):
            raise ValueError(f"Frozen assignment mismatch for {fold.name}")
        metadata_names.append(filename)
    if fold.phase == "replay":
        for filename in (*metadata_names, *fold.artifacts):
            if not equal_file(shard / filename, primary / filename):
                raise ValueError(f"Independent replay mismatch for {fold.name}: {filename}")
    for filename in (*metadata_names, *fold.artifacts):
        target = destination / filename
        original = shard / filename
        if target.exists() and (filename != fold.artifacts[0] or fold.has_artifacts(destination)):
            if not equal_file(original, target):
                raise ValueError(f"Existing durable output differs for {fold.name}: {filename}")
        else:
            copy_atomic(original, target)
    return score


def legacy_fold_in_progress(directory, source):
    path = directory.parent / "h100-logs" / f"{directory.name}.log"
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        recent = stream.read().decode(errors="replace")
    matches = [LEGACY_FOLD.search(line) for line in recent.splitlines() if line.startswith(f"{source} ")]
    return next((int(match[1]) for match in reversed(matches) if match), None)


def finalize_run(folds, canonical):
    if not all(fold.has_artifacts(canonical) for fold in folds):
        return False
    from biowm.bergen_benchmark import write_json

    spec = read_document(canonical / "run-spec.json")
    metrics = {str(fold.number): verify_fold(fold, canonical) for fold in folds}
    write_json(canonical / "summary.json", {"source": folds[0].case.source, "task": "A1",
               "variant": spec["variant"], "folds": metrics})
    return True


def reconcile_outputs(plan, staging, rejected=None):
    changed = False
    busy = {}
    local_status = fresh_record(staging.parent / "cci-h100-status.json", 35) or {}
    local_folds = local_status.get("folds", {})
    for case in plan.cases:
        for phase in PHASES:
            folds = [fold for fold in plan.folds if fold.case == case and fold.phase == phase]
            canonical = case.directory(plan.runs, phase)
            if (canonical / "summary.json").is_file():
                if not all(fold.has_artifacts(canonical) for fold in folds):
                    raise ValueError(f"Existing summary has incomplete fold artifacts: {canonical}")
                continue
            current_local = next((fold.number for fold in folds if fold.name in local_folds
                                  or (fold.staging(staging) / ".cci-recovery").is_dir()), None)
            if current_local is not None:
                busy[case, phase] = current_local
                continue
            with lock_file(canonical / ".lock") as claim:
                if claim is None:
                    busy[case, phase] = legacy_fold_in_progress(canonical, case.source)
                    continue
                primary = case.directory(plan.runs, "primary")
                accepted = case.baseline(plan.runs)
                for fold in folds:
                    stage = fold.staging(staging)
                    if rejected is not None and fold in rejected:
                        continue
                    if (not fold.has_artifacts(canonical) and (stage / "summary.json").is_file()
                            and fold.has_artifacts(stage)):
                        try:
                            promote(fold, stage, canonical, primary, accepted, store=staging.parent)
                        except (ValueError, KeyError, OSError, RuntimeError) as error:
                            if rejected is None:
                                raise
                            rejected.add(fold)
                            print(f"REJECTED {fold.name}: {error}; inspection files in {stage}", flush=True)
                            continue
                        print(f"RECORDED {fold.name}", flush=True)
                if finalize_run(folds, canonical):
                    changed = True
    return changed, busy


def valid_ready(fold, plan, staging, pending, busy):
    directory = plan.directory(fold)
    shard = fold.staging(staging)
    if fold.has_artifacts(directory) or ((shard / "summary.json").is_file() and fold.has_artifacts(shard)):
        return False
    if (shard / ".cci-recovery").is_dir():
        return False
    if (fold.case, fold.phase) in busy and busy[fold.case, fold.phase] in (None, fold.number):
        return False
    if fold.phase == "replay" and not fold.has_artifacts(fold.case.directory(plan.runs, "primary")):
        return False
    return fold not in pending


def launch_priority(fold):
    # Start the remaining expensive folds early so the final GPU is not left with an entire source.
    factor = 10 if fold.case.method == "B07" else 1
    if fold.case.source == "S02":
        factor *= 2
    return (-fold.windows * factor, fold.phase != "replay", fold.name)


def visible_gpus(count=4):
    supplied = os.environ.get("CUDA_VISIBLE_DEVICES")
    if supplied is None:
        supplied = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip().replace("\n", ",")
    devices = supplied.split(",")
    if len(devices) != count or len(set(devices)) != count or any(not d or d.startswith("MIG-") for d in devices):
        raise ValueError(f"ACP needs exactly {count} distinct physical GPUs, got {supplied!r}")
    return devices


def check_runtime(path, observed):
    expected = read_document(path)
    if any(expected[key] != observed[key] for key in
           ("device", "cuda", "python", "torch_threads", "deterministic_algorithms")):
        raise ValueError(f"ACP runtime does not match {path}: {observed['cuda']}")
    for package, version in expected["packages"].items():
        actual = observed["packages"].get(package) or metadata.version(package)
        if str(actual) != str(version):
            raise ValueError(f"{package} version {actual} differs from {version} in {path}")


def preflight(plan, devices, *, extra_locks=()):
    from biowm.prefix_models import DEPENDENCIES

    for method in {case.method for case in plan.cases}:
        for package in DEPENDENCIES[method]:
            metadata.version(package)
    # Probe each mask independently using the same runtime entry as the training process.
    probe = ("import json, torch; from biowm.prefix_models import runtime_lock; "
             "assert torch.cuda.device_count() == 1; device, report = runtime_lock('B07', 'cuda'); "
             "assert torch.cuda.get_device_properties(device).total_memory >= 75 * 1024**3; "
             "torch.zeros(1, device=device).add_(1).item(); print(json.dumps(report))")
    hardware = []
    for token in devices:
        process = subprocess.run([sys.executable, "-B", "-c", probe], cwd=PROJECT,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": token}, text=True,
                                 stdout=subprocess.PIPE, check=True)
        hardware.append(json.loads(process.stdout))
    if any(item["cuda"] != hardware[0]["cuda"] for item in hardware):
        raise ValueError("The H100s do not advertise the same frozen CUDA device")
    for case in plan.cases:
        for phase in PHASES:
            directory = case.directory(plan.runs, phase)
            spec = directory / "run-spec.json"
            lock = directory / "runtime-lock.json"
            if spec.is_file():
                data = read_document(spec)
                if (data["baseline_protocol_sha256"] != sha256(
                        (case.baseline(plan.runs) / "run-spec.json").read_bytes()).hexdigest()):
                    raise ValueError(f"Frozen baseline hash mismatch in {directory}")
                for name, digest in data["source_code_sha256"].items():
                    frozen_source_file(name, digest, plan.payload.parent)
            if lock.is_file():
                check_runtime(lock, hardware[0])
    for lock in extra_locks:
        check_runtime(lock, hardware[0])
    print(f"PREFLIGHT PASS: {len(devices)} × {hardware[0]['cuda']['device_name']}; "
          f"{len(plan.missing())} missing folds", flush=True)


def publish(plan, store, *, additional_jobs=()):
    jobs = [str(case.directory(plan.runs, "primary").relative_to(plan.runs)) for case in plan.cases]
    with lock_file(store / ".resume-h100-index.lock", blocking=True):
        code = subprocess.run([sys.executable, "-B", str(store / "reconcile-h100-index.py"),
                               "--payload", str(plan.payload), "--docs", str(PROJECT / "docs/benchmark-index"),
                               "--receipt", str(store / ".h100-index-reconcile.json"), *jobs,
                               *additional_jobs], cwd=PROJECT).returncode
    if code not in (0, 3):
        raise RuntimeError(f"Formal index reconciliation failed with status {code}")
    return code


def start_fold(fold, token, plan, store, staging, attempt, queue_lock, *, additional_locks=()):
    shard = fold.staging(staging)
    shard.mkdir(exist_ok=True, parents=True)
    # Existing deployments pin the runner alongside their checkpoint payload.
    runner = store / "resume-h100-folds.py"
    if not runner.is_file():
        runner = Path(__file__).with_name("resume_h100_folds.py")
    cmd = [sys.executable, "-B", str(runner), fold.case.source,
           "--payload", str(plan.payload), "--prefix-stem", fold.case.stem, "--method", fold.case.method,
           "--fold", str(fold.number), "--stage", str(shard)]
    if fold.phase == "replay":
        cmd.append("--replay")
    log = shard / "training.log"
    with log.open("a") as stream:
        print(f"\nACP device {token}; attempt {attempt}", file=stream, flush=True)
        child = subprocess.Popen(cmd, cwd=PROJECT, env={**os.environ, "CUDA_VISIBLE_DEVICES": token},
                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                 pass_fds=(queue_lock, *additional_locks))
    print(f"START {fold.name} on {token} PID {child.pid} ({log})", flush=True)
    return child


def stop_workers(children):
    running = [child for child in children if child.poll() is None]
    for child in running:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 15
    for child in running:
        try:
            child.wait(timeout=max(0, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def write_status(store, workers, remaining, legacy, failed, status, *,
                 filename="acp4-status.json", coordinator_pid=None, allocated_gpus=4):
    path = store / filename
    document = {"status": status, "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "host": socket.gethostname(), "pid": os.getpid(), "remaining": remaining,
                "allocated_gpus": allocated_gpus,
                "workers": {token: {"fold": fold.name, "pid": child.pid}
                            for token, (fold, child) in workers.items()},
                "legacy": [f"{case.source}/{case.method}/{phase}/{number}"
                           for (case, phase), number in legacy.items()],
                "exhausted": sorted(fold.name for fold in failed)}
    if coordinator_pid is not None:
        document["coordinator_pid"] = coordinator_pid
    write_status_record(path, document)


def idle_recovery_folds(plan, state, names):
    missing = {fold.name: fold for fold in plan.missing()}
    if not names <= {fold.name for fold in plan.folds}:
        raise ValueError("Choose folds in the frozen ACP plan")
    pending = names & missing.keys()
    occupied = {worker["fold"] for worker in state["workers"].values()}
    if pending & occupied or not pending <= set(state.get("exhausted", ())):
        raise RuntimeError("Idle recovery requires outstanding folds the original coordinator has stopped retrying")
    if pending and missing.keys() - occupied - set(state.get("exhausted", ())):
        raise RuntimeError("The original coordinator still has work it can assign to the idle cards")
    return [missing[name] for name in sorted(pending)]


def idle_recovery_devices(state):
    probe = ["nvidia-smi", "--format=csv,noheader"]
    inventory = subprocess.check_output(
        [*probe, "--query-gpu=uuid,name"], text=True, timeout=8).splitlines()
    devices = dict(tuple(part.strip() for part in row.split(",", 1)) for row in inventory)
    if len(devices) != 4 or any("H100" not in name for name in devices.values()):
        raise RuntimeError("Idle recovery requires the original four physical H100s in this container")
    if not state["workers"].keys() <= devices.keys():
        raise RuntimeError("The visible H100s do not match the active four-card coordinator")
    assigned = subprocess.check_output(
        [*probe, "--query-compute-apps=gpu_uuid"], text=True, timeout=8).splitlines()
    return sorted(devices.keys() - state["workers"].keys() - {line.strip() for line in assigned})


def verify_idle_recovery(fold, plan, store, staging):
    destination = plan.directory(fold)
    with lock_file(destination / ".lock", blocking=True):
        if not fold.has_artifacts(destination):
            promote(fold, fold.staging(staging), destination, fold.case.directory(plan.runs, "primary"),
                    fold.case.baseline(plan.runs), store=store)
        verify_fold(fold, destination)


def recover_local_fold(plan, store, name):
    staging = store / "acp4-folds"
    fold = next((fold for fold in plan.missing() if fold.name == name), None)
    if fold is None:
        raise ValueError(f"No unfinished frozen fold named {name}")
    shard = fold.staging(staging)
    if not (shard / f".{fold.case.method}.fold-{fold.number}.training.pt").is_file():
        raise ValueError(f"No saved optimizer checkpoint for {name}")
    if not valid_ready(fold, plan, staging, (), {}):
        raise RuntimeError(f"{name} is not ready for recovery")
    devices = visible_gpus(1)
    preflight(plan, devices, extra_locks=(shard / "runtime-lock.json",))
    with lock_file(store / ".cci-acp4-recovery.lock") as owner:
        if owner is None:
            raise RuntimeError("A local fold recovery is already running")
        marker = shard / ".cci-recovery"
        marker.mkdir()
        worker = None
        state = "stopped"
        status_file = "cci-acp4-recovery-status.json"
        try:
            if (store / ".acp4-coordinator").exists() or active_allocation(store):
                raise RuntimeError("An ACP allocation owns the fold queue")
            if fold not in plan.missing():
                return 0
            busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                            "--format=csv,noheader"], text=True).strip()
            if busy:
                raise RuntimeError("CCI H100 already has a compute process")
            device, = devices
            worker = start_fold(fold, device, plan, store, staging, 1, owner.fileno())
            while worker.poll() is None:
                write_status(store, {device: (fold, worker)}, 1, {}, set(), "running",
                             filename=status_file, allocated_gpus=1)
                time.sleep(10)
            if worker.returncode:
                raise RuntimeError(f"{name} exited with status {worker.returncode}; see {shard / 'training.log'}")
            verify_idle_recovery(fold, plan, store, staging)
            state = "completed"
            print(f"VERIFIED {name}", flush=True)
        finally:
            if worker is not None:
                stop_workers([worker])
            marker.rmdir()
            write_status(store, {}, int(state != "completed"), {}, set(), state,
                         filename=status_file, allocated_gpus=1)
    return 0


def retry_idle_folds(plan, store, names):
    state = active_allocation(store)
    if state is None or state["host"] != socket.gethostname():
        raise RuntimeError("Run idle recovery in the existing four-H100 ACP task's terminal")
    staging = store / "acp4-folds"
    pending = idle_recovery_folds(plan, state, set(names))
    if not pending:
        print("The requested folds are already in the formal run directories", flush=True)
        return 0
    with claim_allocation(store), lock_file(store / ".acp4-idle-recovery.lock") as owner:
        if owner is None:
            raise RuntimeError("Idle recovery already has an active worker or coordinator")
        current = active_allocation(store)
        if current is None or (current["host"], current["pid"]) != (state["host"], state["pid"]):
            raise RuntimeError("The original four-card coordinator changed during the claim")
        pending = idle_recovery_folds(plan, current, set(names))
        devices = idle_recovery_devices(current)[:len(pending)]
        if pending and not devices:
            raise RuntimeError("The current four-card container has no free H100")
        if pending:
            preflight(plan, devices)
        workers = {}
        failures = set()
        outcome = "stopped"
        heartbeat = 0
        try:
            while pending or workers:
                for token in devices:
                    if not pending or token in workers:
                        continue
                    fold = pending.pop(0)
                    shard = fold.staging(staging)
                    log = shard / "training.log"
                    previous = (re.findall(r"^ACP device \S+; attempt (\d+)",
                                           log.read_text(errors="replace"), re.MULTILINE) if log.is_file() else [])
                    if fold.has_artifacts(shard) and (shard / "summary.json").is_file():
                        verify_idle_recovery(fold, plan, store, staging)
                    elif valid_ready(fold, plan, staging, (), {}):
                        attempt = int(previous[-1]) + 1 if previous else 1
                        workers[token] = fold, start_fold(fold, token, plan, store, staging, attempt, owner.fileno())
                    else:
                        failures.add(fold)
                        print(f"Waiting for frozen inputs for {fold.name}", flush=True)
                for token, (fold, child) in list(workers.items()):
                    code = child.poll()
                    if code is None:
                        continue
                    del workers[token]
                    if code:
                        failures.add(fold)
                        print(f"FAILED {fold.name} exit={code}; inspect the fold log", flush=True)
                    else:
                        verify_idle_recovery(fold, plan, store, staging)
                        print(f"VERIFIED {fold.name}", flush=True)
                now = time.monotonic()
                if now >= heartbeat:
                    write_status(store, workers, len(plan.missing()), {}, failures, "running",
                                 filename="acp4-idle-status.json", coordinator_pid=state["pid"])
                    heartbeat = now + 15
                if pending or workers:
                    time.sleep(5)
            if failures or set(names).intersection(fold.name for fold in plan.missing()):
                raise RuntimeError("One or more requested idle recovery folds still need review")
            outcome = "completed"
            return 0
        finally:
            stop_workers([child for _, child in workers.values()])
            write_status(store, {}, len(plan.missing()), {}, failures, outcome,
                         filename="acp4-idle-status.json", coordinator_pid=state["pid"])


def execute(plan, devices, store, queue_lock):
    staging = store / "acp4-folds"
    attempts = {}
    workers = {}
    failed = set()
    heartbeat = 0
    legacy = {}
    complete = False
    try:
        index_status = publish(plan, store)
        while True:
            for token, (fold, child) in list(workers.items()):
                code = child.poll()
                if code is None:
                    continue
                del workers[token]
                if code:
                    print(f"FAILED {fold.name} exit={code}; {fold.staging(staging) / 'training.log'}", flush=True)
                    if attempts[fold] >= MAX_ATTEMPTS:
                        failed.add(fold)
                else:
                    print(f"FINISHED {fold.name}", flush=True)

            changed, legacy = reconcile_outputs(plan, staging, failed)
            if changed:
                index_status = publish(plan, store)
            missing = plan.missing()
            if not missing and not workers and not legacy:
                if index_status:
                    index_status = publish(plan, store)
                if index_status:
                    raise RuntimeError("Full fold outputs exist but the formal replay index is still incomplete")
                print("COMPLETE: all nine ACP cases independently replayed and indexed", flush=True)
                complete = True
                return 0

            busy = {fold for fold, _ in workers.values()} | failed
            ready = sorted((fold for fold in missing if valid_ready(fold, plan, staging, busy, legacy)),
                           key=launch_priority)
            free = [token for token in devices if token not in workers]
            for token, fold in zip(free, ready):
                attempts[fold] = attempts.get(fold, 0) + 1
                workers[token] = (fold, start_fold(fold, token, plan, store, staging, attempts[fold], queue_lock))
            if not workers and not legacy and failed:
                raise RuntimeError("Exhausted retries for: " + ", ".join(sorted(fold.name for fold in failed)))
            if not workers and not legacy and not ready:
                raise RuntimeError("No runnable fold remains and the queue is incomplete")
            now = time.monotonic()
            if now >= heartbeat:
                write_status(store, workers, len(missing), legacy, failed, "running")
                print(f"STATUS {len(workers)}/4 GPU workers, {len(missing)} missing folds, "
                      f"{len(legacy)} legacy phase locks, {len(failed)} exhausted folds", flush=True)
                heartbeat = now + 60
            time.sleep(5)
    finally:
        stop_workers([child for _, child in workers.values()])
        write_status(store, {}, len(plan.missing()), legacy, failed, "completed" if complete else "stopped")


def print_plan(plan):
    print("Source Method Primary remaining Replay remaining Training windows remaining")
    missing = plan.missing()
    for case in plan.cases:
        folds = [fold for fold in missing if fold.case == case]
        counts = [sum(fold.phase == phase for fold in folds) for phase in PHASES]
        print(case.source, case.method, *counts, sum(fold.windows for fold in folds))
    print(f"{len(plan.cases)} evaluations; {len(missing)} unfinished folds")


def process_identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return stat[19] if stat[0] not in {"X", "Z"} else None


def running_acp(store):
    return active_allocation(store) is not None


def write_cci_status(store, processes):
    path = store / "cci-h100-status.json"
    temporary = path.with_suffix(".tmp")
    document = {"updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "host": socket.gethostname(),
                "folds": {fold.name: pid for (pid, _), fold in processes.items() if fold is not None}}
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def legacy_processes(plan, store):
    script = str(store / "resume-h100-folds.py")
    cases = set(plan.cases)
    by_phase = {(fold.case.source, fold.case.stem, fold.case.method, fold.phase, fold.number): fold
                for fold in plan.folds}
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().decode(errors="replace").strip("\0").split("\0")
        except OSError:
            continue
        if not Path(args[0]).name.startswith("python") or script not in args[:4] or "--stage" in args:
            continue
        if not all(option in args for option in ("--payload", "--prefix-stem", "--method")):
            continue
        if Path(args[args.index("--payload") + 1]).resolve() != plan.payload:
            continue
        source = args[args.index(script) + 1]
        stem = args[args.index("--prefix-stem") + 1]
        method = args[args.index("--method") + 1]
        phase = "replay" if "--replay" in args else "primary"
        case = Case(source, stem, method)
        if case not in cases:
            continue
        fold = by_phase.get((source, stem, method, phase,
                             legacy_fold_in_progress(case.directory(plan.runs, phase), source)))
        pid = int(cmdline.parent.name)
        identity = process_identity(pid)
        if identity is not None:
            yield (pid, identity), fold


def handoff_local(plan, store):
    watched = {}
    signaled = set()
    print("Waiting for the four-H100 ACP coordinator before yielding local workers at a fold boundary", flush=True)
    while True:
        processes = dict(legacy_processes(plan, store))
        write_cci_status(store, processes)
        if not running_acp(store):
            watched.clear()
        else:
            if not processes:
                print("Local GPU workers have released the queue to ACP", flush=True)
                return 0
            for key, fold in processes.items():
                if fold is not None:
                    watched.setdefault(key, fold)
                target = watched.get(key)
                if target is None or key in signaled or not target.has_artifacts(plan.directory(target)):
                    continue
                verify_fold(target, plan.directory(target))
                pid, identity = key
                if process_identity(pid) == identity and running_acp(store):
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        continue
                    signaled.add(key)
                    print(f"HANDOFF {target.name}: verified fold before releasing local PID {pid}", flush=True)
        time.sleep(5)


def recover_historical_folds(plan, store, names):
    staging = store / "acp4-folds"
    pending = {fold.name: fold for fold in plan.folds if fold.name in names}
    if pending.keys() != set(names):
        raise ValueError("Choose folds in the current ACP plan")
    for fold in pending.values():
        spec = read_document(fold.staging(staging) / "run-spec.json")
        if spec["source_code_sha256"].get("grouped_prefix.py") != HISTORICAL_PREFIX_SHA256:
            raise ValueError(f"{fold.name} does not use the retained historical source")
    frozen_source_file("grouped_prefix.py", HISTORICAL_PREFIX_SHA256, store)
    print("Watching completed historical ACP shards: " + ", ".join(sorted(pending)), flush=True)
    while pending:
        waiting_for_outputs = []
        for name, fold in list(pending.items()):
            destination = plan.directory(fold)
            shard = fold.staging(staging)
            if not fold.has_artifacts(destination) and not (
                    (shard / "summary.json").is_file() and fold.has_artifacts(shard)):
                waiting_for_outputs.append(name)
                continue
            # Keep publication from seeing the recovered last fold before its run summary.
            with lock_file(store / ".resume-h100-index.lock") as index_guard:
                if index_guard is None:
                    continue
                with lock_file(destination / ".lock") as owner:
                    if owner is None:
                        continue
                    if not fold.has_artifacts(destination):
                        promote(fold, shard, destination, fold.case.directory(plan.runs, "primary"),
                                fold.case.baseline(plan.runs), store=store)
                        print(f"Recovered {name} from the historical ACP shard", flush=True)
                    verify_fold(fold, destination)
                    if not (destination / "summary.json").is_file():
                        siblings = [other for other in plan.folds if (other.case, other.phase) == (fold.case, fold.phase)]
                        finalize_run(siblings, destination)
                    del pending[name]
        if pending:
            status = fresh_record(store / "acp4-status.json", 180)
            if waiting_for_outputs and status and status["status"] in {"completed", "stopped"}:
                raise RuntimeError("ACP ended before these historical shards were complete: "
                                   + ", ".join(sorted(waiting_for_outputs)))
            time.sleep(10)


def handle_signal(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true", help="print the workload without accessing GPUs")
    action.add_argument("--preflight", action="store_true", help="verify the actual four-H100 allocation")
    action.add_argument("--handoff-local", action="store_true", help="yield local legacy workers after saved folds")
    action.add_argument("--recover-historical", nargs="+", metavar="FOLD", help="watch named historical shards and verify write-back")
    action.add_argument("--retry-idle", nargs="+", metavar="FOLD", help="retry released folds on idle GPUs in the original ACP task")
    action.add_argument("--recover-local-fold", metavar="FOLD", help="resume one checkpoint on an idle local H100")
    args = parser.parse_args()
    plan = Plan(STORE / "payload")
    if args.plan:
        print_plan(plan)
        return 0
    if args.handoff_local:
        with lock_file(STORE / ".acp4-local-handoff.lock") as owner:
            if owner is None:
                raise RuntimeError("A local handoff monitor is already running")
            return handoff_local(plan, STORE)
    if args.recover_historical:
        with lock_file(STORE / ".acp4-recover-historical.lock") as owner:
            if owner is None:
                raise RuntimeError("A historical ACP recovery monitor is already running")
            recover_historical_folds(plan, STORE, args.recover_historical)
        return 0
    if args.retry_idle:
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGHUP, handle_signal)
        return retry_idle_folds(plan, STORE, args.retry_idle)
    if args.recover_local_fold:
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        return recover_local_fold(plan, STORE, args.recover_local_fold)

    if not args.preflight and running_acp(STORE):
        raise RuntimeError("An ACP coordinator is already reporting an active allocation")
    devices = visible_gpus()
    preflight(plan, devices)
    if args.preflight:
        return 0
    with claim_allocation(STORE), lock_file(STORE / ".acp4-h100.lock") as owner:
        if owner is None or running_acp(STORE):
            raise RuntimeError("Another ACP allocation already owns this queue")
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        return execute(plan, devices, STORE, owner.fileno())


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
