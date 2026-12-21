"""Stage verified CCI and ACP results for the next GitHub index update."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep

from acquire_share import atomic_json
from watch_cci_acceptance import (A4_B07_FOLDS, PROJECT, S09_REFERENCE_METHODS, S09_REFERENCE_RUN,
                                  acceptance_jobs, read_receipt)


INDEX_FILES = ("candidate-source-coverage.csv", "data-task-method.csv",
               "simple-references.csv", "source-method-progress.csv")
REPLAY_FILES = ("data-task-method.csv", "simple-references.csv")
JOBS = {
    "m07-a1-b06": ("M07", "A1", "B06", "M07/a1-b06-h100-v1", 7),
    "m07-a1-b07": ("M07", "A1", "B07", "M07/a1-b07-h100-v1", 7),
    "m07-a1-b08": ("M07", "A1", "B08", "M07/a1-b08-h100-v1", 7),
    "m07-a4-b06": ("M07", "A4", "B06", "M07/a4-origin-frame-B06-h100-v1", 7),
    "m07-a4-b08": ("M07", "A4", "B08", "M07/a4-origin-frame-B08-h100-v1", 7),
    "s02-a4-b08": ("S02", "A4", "B08", "S02/a4-observation-update-B08-h100-v1", 5),
    "s09-a1-b07": ("S09", "A1", "B07", "S09/a1-b07-h100-v1", 3),
    **{f"s09-a1-{method.replace('_', '-')}": ("S09", "A1", method, f"S09/{S09_REFERENCE_RUN}", 3)
       for method in S09_REFERENCE_METHODS},
    **{
        f"{source.lower()}-a4-b07": (
            source, "A4", "B07", f"{source}/a4-observation-update-B07-h100-v1" if source == "S02"
            else f"{source}/a4-origin-frame-B07-h100-v1", count,
        )
        for source, count in A4_B07_FOLDS.items()
    },
}


def replay_rows(files):
    found = set()
    for contents in files:
        for row in csv.DictReader(StringIO(contents.decode("utf-8"), newline="")):
            if row["execution_status"] != "replayed":
                continue
            binding = row["source_id"], row["task"], row["method_id"]
            found.update((*binding, evidence["run"], evidence["replay"], evidence["folds"])
                         for evidence in json.loads(row["run_evidence"]) if evidence["replay"])
    return found


def replays(directory):
    return replay_rows((directory / name).read_bytes() for name in REPLAY_FILES)


def shared_replay_files(payload):
    index = payload / "runs/index"
    return {name: (index / name).read_bytes() for name in REPLAY_FILES if (index / name).is_file()}


def acp_index_pending(payload):
    store = payload.parent
    return any(read_receipt(store / name).get("status") == "running"
               for name in ("acp4-status.json", "acp2-status.json"))


def published_index(payload):
    root = payload.parent / "published-index"
    receipt = read_receipt(root / "current.json")
    commit = receipt["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Invalid published index commit")
    directory = root / commit
    if sha256((directory / "source-method-progress.csv").read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("The published source-method index differs from its receipt")
    return commit, replays(directory)


def replay_key(job):
    source, task, method, run, folds = JOBS[job]
    return source, task, method, run, f"{run}-replay", folds


def stage_index(payload, root, previous_replays, pending):
    with TemporaryDirectory(prefix=".index-", dir=root) as temp:
        batch = Path(temp) / "index"
        environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        subprocess.run([sys.executable, "-B", "-m", "biowm.evidence", "--payload", str(payload),
                        "--output", str(batch)], cwd=PROJECT, env=environment, check=True)
        new_replays = replays(batch)
        if not previous_replays <= new_replays:
            raise ValueError("The rebuilt index omits a previously accepted independent replay")
        if any(replay_key(name) not in new_replays for name in pending):
            raise ValueError("The rebuilt index omits a newly accepted CCI independent replay")
        digests = {name: sha256((batch / name).read_bytes()).hexdigest() for name in INDEX_FILES}
        identity = sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
        target = root / identity
        if target.exists():
            if any(sha256((target / name).read_bytes()).hexdigest() != digest for name, digest in digests.items()):
                raise ValueError("The existing staged index differs from its file hashes")
        else:
            batch.rename(target)
    return {"directory": identity, "files_sha256": digests}


def stage_matches(root, stage):
    if not stage:
        return False
    directory = stage["directory"]
    digests = stage["files_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", directory) or set(digests) != set(INDEX_FILES):
        return False
    target = root / directory
    try:
        return all(sha256((target / name).read_bytes()).hexdigest() == digest for name, digest in digests.items())
    except FileNotFoundError:
        return False


def refresh(payload, root):
    commit, public = published_index(payload)
    shared = shared_replay_files(payload)
    shared_replays = replay_rows(shared.values())
    new_shared = shared_replays - public
    acp_pending = acp_index_pending(payload)
    jobs = acceptance_jobs(payload)
    unpublished = sorted(name for name in JOBS if name in jobs and replay_key(name) not in public)
    pending = [name for name in unpublished if jobs[name][1]]
    receipt = root / "current.json"
    previous = read_receipt(receipt)
    state = {"published_commit": commit, "accepted_to_stage": pending, "unpublished_jobs": unpublished,
             "acp_index_pending": acp_pending, "shared_replays_to_stage": len(new_shared),
             "shared_evidence_sha256": {name: sha256(data).hexdigest() for name, data in shared.items()}}
    needs_stage = bool(pending or new_shared)
    if (all(previous.get(key) == value for key, value in state.items())
            and (not needs_stage or stage_matches(root, previous.get("candidate")))):
        return previous

    staged = stage_index(payload, root, public | shared_replays, pending) if needs_stage else None
    if shared != shared_replay_files(payload):
        raise ValueError("The shared index changed during CCI staging. Recheck the latest accepted replays.")
    if staged and published_index(payload)[0] != commit:
        raise ValueError("The published index changed during CCI staging. Recheck the published replays.")
    state.update({"status": "staged" if staged else "waiting_for_acceptance" if unpublished or acp_pending else "up_to_date",
                  "candidate": staged, "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    atomic_json(receipt, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--once", action="store_true", help="Inspect the index and stage any newly accepted results once")
    args = parser.parse_args()
    payload = args.payload.resolve()
    root = payload / "runs/cci-followup-index"
    root.mkdir(exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last_output = None
        while True:
            try:
                state = refresh(payload, root)
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                if args.once:
                    raise
                output = f"CCI index staging needs review: {error}"
            else:
                output = json.dumps(state, sort_keys=True)
                if args.once or state["status"] == "up_to_date":
                    print(output, flush=True)
                    return
            if output != last_output:
                print(output, flush=True)
                last_output = output
            sleep(30)


if __name__ == "__main__":
    main()
