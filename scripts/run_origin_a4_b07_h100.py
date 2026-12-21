"""Run the scheduled CCI B07 origin-frame scores after matching ACP A1 fits land."""

import argparse
import fcntl
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from unittest.mock import patch

CASES = {"S01": ("a1-prefix-B07-h100-v1", 2), "S04": ("a1-optofgfr-B07-h100-v1", 3),
         "S05": ("a1-prefix-B07-h100-v1", 2),
         "M02": ("a1-moma-B07-h100-v1", 6)}
VERIFIED = "h100_observation_update_replays_verified"


def queue_folder(payload, source):
    return payload / "pilot-runs" / source / "cci-a4-b07-followup-h100"


def write_receipt(path, document):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def check_receipt(path, source, method, folds):
    content = path.read_bytes()
    data = json.loads(content)
    shared_s04 = source == "S04" and method == "persistence"
    identity = (source, "A4", VERIFIED)
    if (tuple(data.get(key) for key in ("source", "task", "status")) != identity
            or (not shared_s04 and data.get("method") != method)
            or set(data["references" if shared_s04 else "folds"]) != folds):
        raise ValueError(f"{path} does not verify the scheduled A4 protocol")
    return sha256(content).hexdigest()


def fits_ready(runs, stem, source, folds):
    first = runs / stem
    replay = first.with_name(first.name + "-replay")
    if not all((run / "summary.json").is_file() for run in (first, replay)):
        return False
    a, b = ((run / "summary.json").read_bytes() for run in (first, replay))
    summary = json.loads(a)
    if a != b or (summary.get("source"), summary.get("task")) != (source, "A1") or set(summary["folds"]) != folds:
        raise ValueError(f"{source} B07 primary and replay summaries differ from the frozen A1 folds")
    required = (name for fold in folds for name in (f"fold-{fold}.json", f"B07.fold-{fold}.metrics.json", f"B07.fold-{fold}.pt"))
    return all((run / name).is_file() for name in required for run in (first, replay))


def score(payload, source):
    if source == "S04":
        from biowm import s04_a4
        from scripts.publish_s04_a4 import publish_b07

        s04_a4.run(payload, ("B07",), None)
        publish_b07(payload)
        return
    scorer = import_module(f"scripts.run_{source.lower()}_a4")
    if source == "M02":
        if scorer.run(payload, ("B07",)):
            raise RuntimeError(f"{source} B07 A4 scoring failed")
    else:
        with patch.object(scorer, "METHODS", ("B07",)):
            scorer.run(payload)


def run(payload, source, *, ready_only=False):
    stem, count = CASES[source]
    folds = {str(fold) for fold in range(1, count + 1)}
    runs = payload / "runs" / source
    reference = runs / ("a4-acceptance.json" if source == "S04" else "a4-persistence-verification.json")
    receipt = runs / "a4-b07-verification.json"
    queue = queue_folder(payload, source)
    queue.mkdir(parents=True, exist_ok=True)
    with (queue / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt.is_file():
            check_receipt(receipt, source, "B07", folds)
            return
        reference_sha = check_receipt(reference, source, "persistence", folds)
        request = {"source": source, "task": "A4", "method": "B07", "a1_run": stem,
                   "folds": count, "reference_sha256": reference_sha}
        path = queue / "request.json"
        if path.is_file() and json.loads(path.read_bytes()) != request:
            raise ValueError(f"{source} B07 A4 request differs from its verified persistence reference")
        write_receipt(path, request)
        status = queue / "status.json"
        write_receipt(status, {"pid": os.getpid(), "status": "waiting_for_a1"})
        print(f"{source} A4 B07 waits for paired A1 folds; full acceptance uses all {count} folds", flush=True)

        def complete():
            return fits_ready(runs, stem, source, folds)

        from scripts.run_origin_b07_paired_folds import wait_and_score

        first = runs / stem
        fits = first, first.with_name(first.name + "-replay")
        scorer = import_module("biowm.s04_a4" if source == "S04" else f"scripts.run_{source.lower()}_a4")
        if not wait_and_score(payload, fits, folds, status, reference, reference_sha, source, scorer, complete,
                              ready_only=ready_only):
            return
        if check_receipt(reference, source, "persistence", folds) != reference_sha:
            raise ValueError(f"{source} B07 A4 persistence reference changed while waiting")
        write_receipt(status, {"pid": os.getpid(), "status": "scoring"})
        score(payload, source)
        check_receipt(receipt, source, "B07", folds)
        write_receipt(status, {"pid": os.getpid(), "status": "verified"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--source", choices=CASES, required=True)
    parser.add_argument("--ready-only", action="store_true", help="Score available pairs and release the GPU")
    args = parser.parse_args()
    run(args.payload.resolve(), args.source, ready_only=args.ready_only)


if __name__ == "__main__":
    main()
