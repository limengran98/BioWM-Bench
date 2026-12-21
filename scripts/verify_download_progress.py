"""Audit the current Tahoe and S09 download receipts and rehash new Tahoe files."""

import argparse
from pathlib import Path
import re
from time import sleep

from acquire_share import verify
from verify_download_completion import VERIFIED, read, verify_file


MAIN_COMPLETION = re.compile(r"^O09/(\S+) (?:downloaded|present|reused)\b")
REPAIR_COMPLETION = re.compile(r"^(data/\S+) checksum retry (?:downloaded|present)$")


def main_increment(log, progress, previous, items):
    old_files, old_bytes = previous
    difference = progress["verified_files"] - old_files
    expected = progress["verified_bytes"] - old_bytes
    if difference == expected == 0:
        return []
    if difference <= 0 or expected <= 0:
        raise ValueError("The supplied Tahoe baseline is inconsistent with this download report")
    marker = f"Tahoe {progress['verified_files']}/{progress['planned_files']} files verified,"
    snapshot = None
    for attempt in range(2):
        completed = []
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                if match := MAIN_COMPLETION.match(line):
                    completed.append(match[1])
                elif line.startswith(marker):
                    snapshot = completed.copy()
        if snapshot is not None:
            break
        if attempt == 0:
            # The downloader publishes its JSON report just before emitting the matching log line.
            sleep(0.25)
    if snapshot is None or difference > len(snapshot):
        raise ValueError("The supplied Tahoe baseline does not match this download log")
    names = snapshot[-difference:]
    if (len(set(names)) != difference or any(name not in items for name in names) or
            sum(items[name]["bytes"] for name in names) != expected):
        raise ValueError("The new Tahoe log entries do not account for the byte change from the baseline")
    return names


def completed_repairs(log):
    if not log.is_file():
        return []
    lines = log.read_text(encoding="utf-8").rsplit(" serial checksum retries\n", 1)[-1].splitlines()
    return list(dict.fromkeys(match[1] for line in lines if (match := REPAIR_COMPLETION.match(line))))


def tahoe_progress(store, source, baseline, previous_repairs):
    payload = store / "payload"
    main = read(payload / "data/manifests/O09.live-progress.json")
    raw = (payload / "data/raw/O09").resolve()
    items = {item["name"]: item for item in source["files"]}
    planned = sum(item["bytes"] for item in items.values())
    if (main["planned_files"], main["planned_bytes"], Path(main["storage_root"]).resolve()) != (len(items), planned, raw):
        raise ValueError("Tahoe progress does not belong to the pinned plan and payload")
    new_main = main_increment(store / "tahoe-live-resume.log", main, baseline, items) if baseline else []
    repairs = completed_repairs(store / "O09-checksum-retry-queue.log")
    if previous_repairs > len(repairs):
        raise ValueError("The repair baseline exceeds the current repair log")
    ledger = read(payload / "acquisition-status.json") | read(payload / "acquisition-supplemental.json")
    ready = {}
    for name, item in items.items():
        row = ledger.get(f"O09/{name}", {})
        if row.get("status") not in VERIFIED:
            continue
        path = (raw / name).resolve()
        if not path.is_relative_to(raw):
            raise ValueError(f"Unsafe Tahoe path: {name}")
        ready[name], _ = verify_file(path, item, row, "O09")
    total = sum(row["bytes"] for row in ready.values())
    if len(ready) < main["verified_files"] or total < main["verified_bytes"] or set(repairs) - ready.keys():
        raise ValueError("Tahoe readiness reported by the download logs exceeds the verified receipt inventory")
    rehash = set(new_main) | set(repairs[previous_repairs:])
    for name in rehash:
        if name not in ready or verify(Path(ready[name]["path"]), items[name]) != ready[name]["sha256"]:
            raise ValueError(f"Independent Tahoe checksum differs for {name}")
    return main, (len(ready), total), (len(items), planned), len(repairs), len(rehash)


def s09_completion(payload, source):
    path = payload / "data/manifests/S09.completion-verification.json"
    if not path.is_file():
        return None
    proof = read(path)
    items = {item["name"]: item for item in source["files"]}
    files = {row["file"]: row for row in proof["files"]}
    total = sum(item["bytes"] for item in items.values())
    if (proof.get("source"), proof.get("status"), proof.get("verified_files"), proof.get("verified_bytes")) != (
            "S09", "acquired", len(items), total) or len(proof["files"]) != len(items) or items.keys() != files.keys():
        raise ValueError("S09 completion receipt does not match the pinned archives")
    for name, item in items.items():
        row = files[name]
        if ((payload / "data/raw/S09" / name).stat().st_size != item["bytes"] or row["bytes"] != item["bytes"] or
                row["upstream_checksum"] != item["upstream_checksum"] or row.get("zip_members_crc_verified", 0) <= 0):
            raise ValueError(f"S09 archive evidence differs for {name}")
    return len(items), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--since-main", type=int, nargs=2, metavar=("FILES", "BYTES"))
    parser.add_argument("--since-repairs", type=int, default=0)
    args = parser.parse_args()
    if args.since_repairs < 0 or (args.since_main and min(args.since_main) < 0):
        parser.error("Verification baselines must be nonnegative")
    sources = read(args.plan)["sources"]
    store = args.store.resolve()
    main, ready, planned, repairs, rehashed = tahoe_progress(
        store, sources["O09"], args.since_main, args.since_repairs,
    )
    print(f"Tahoe main {main['updated_utc']} {main['verified_files']} files {main['verified_bytes']} bytes")
    print(f"Tahoe combined {ready[0]}/{planned[0]} files {ready[1]}/{planned[1]} bytes")
    print(f"Tahoe repairs {repairs}, independently rehashed {rehashed} selected files")
    if s09 := s09_completion(store / "payload", sources["S09"]):
        print(f"S09 has {s09[0]} verified archives containing {s09[1]} bytes")


if __name__ == "__main__":
    main()
