"""Verify a completed in-place Tahoe or S09 download and refresh its source manifest."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time
from zipfile import ZipFile

from acquire_share import atomic_json, local_checksum


VERIFIED = {"downloaded", "present", "reused"}
SOURCES = ("S09", "O09")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_complete(source, items, progress):
    if progress["status"] != "complete":
        return False
    sizes = {item["name"]: item["bytes"] for item in items}
    if source == "S09":
        rows = progress["files"]
        verified = {row["name"]: row["verified_bytes"] for row in rows if row["status"] in VERIFIED}
        if len(rows) != len(sizes) or verified != sizes:
            raise ValueError("Completed S09 progress does not match its pinned archive sizes")
    elif (progress["verified_files"], progress["planned_files"], progress["verified_bytes"], progress["planned_bytes"]) != (
            len(sizes), len(sizes), sum(sizes.values()), sum(sizes.values())):
        raise ValueError("Completed Tahoe progress does not match its pinned file list")
    return True


def verify_file(path, item, ledger, source):
    before = path.stat()
    checksum = item["upstream_checksum"]
    algorithm, expected = checksum.split(":", 1)
    sha = ledger.get("sha256", "")
    if (not path.is_file() or before.st_size != item["bytes"] or ledger.get("bytes") != item["bytes"]
            or ledger.get("status") not in VERIFIED or not isinstance(sha, str) or len(sha) != 64):
        raise ValueError(f"The download receipt or on-disk size differs for {path}")

    if source == "O09" and algorithm == "sha256":
        if sha != expected:
            raise ValueError(f"The Tahoe SHA-256 receipt differs from the upstream pin for {path}")
        verification = {"method": "pinned_sha256_receipt_and_file_size"}
    else:
        computed_sha, computed_upstream = local_checksum(path, checksum)
        if (computed_sha, computed_upstream) != (sha, expected):
            raise ValueError(f"The independent checksum differs from the receipt or upstream pin for {path}")
        verification = {"method": "independent_hash"}
        if source == "S09":
            with ZipFile(path) as archive:
                failed = archive.testzip()
                if failed is not None:
                    raise ValueError(f"ZIP member CRC failed for {path.name}: {failed}")
                verification["zip_members_crc_verified"] = len(archive.infolist())
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError(f"File changed during download verification: {path}")
    row = {"status": ledger["status"], "file": item["name"], "path": str(path), "sha256": sha,
           "bytes": item["bytes"], "upstream_url": item["url"]}
    evidence = {"file": item["name"], "bytes": item["bytes"], "sha256": sha, "upstream_checksum": checksum,
                **verification}
    return row, evidence


def finalize(payload, source, source_plan, progress):
    items = source_plan["files"]
    if not check_complete(source, items, progress):
        raise ValueError("The download has no terminal success report")
    raw = payload / "data" / "raw" / source
    if Path(progress["storage_root"]).resolve() != raw.resolve():
        raise ValueError("The completed download belongs to a different payload")
    receipts = read(payload / "acquisition-status.json") | read(payload / "acquisition-supplemental.json")
    rows, evidence = [], []
    for item in items:
        name = item["name"]
        path = (raw / name).resolve()
        if not path.is_relative_to(raw.resolve()):
            raise ValueError(f"Unsafe completed archive path: {name}")
        row, proof = verify_file(path, item, receipts[f"{source}/{name}"], source)
        rows.append(row)
        evidence.append(proof)

    total = sum(row["bytes"] for row in rows)
    manifests = payload / "data" / "manifests"
    manifest = manifests / f"{source}.json"
    previous = read(manifest)
    if (previous["schema"], previous["source_id"]) != ("biowm-source-acquisition-v1", source):
        raise ValueError(f"Unexpected source manifest: {manifest}")
    atomic_json(manifest, {**previous, "acquisition_status": "acquired", "verified_files": len(rows),
                          "planned_files": len(rows), "verified_bytes": total, "planned_bytes": total,
                          "partial_bytes": 0, "files": rows})
    receipt = manifests / f"{source}.completion-verification.json"
    atomic_json(receipt, {"source": source, "status": "acquired",
                          "verified_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "download_report_utc": progress["updated_utc"], "verified_files": len(rows),
                          "verified_bytes": total, "files": evidence})
    return receipt


def watch(payload, source, source_plan, interval):
    manifests = payload / "data" / "manifests"
    progress = manifests / f"{source}.live-progress.json"
    state = None
    with (manifests / f".{source}.completion-verification.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            report = read(progress)
            if check_complete(source, source_plan["files"], report):
                print(f"{source} download complete, validating final files", flush=True)
                print(f"Verified {source} and published {finalize(payload, source, source_plan, report)}", flush=True)
                return
            if not interval:
                raise SystemExit(f"{source} download is {report['status']}")
            if state != report["status"]:
                print(f"{source} download is {report['status']}; waiting for a complete report", flush=True)
                state = report["status"]
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--follow", type=int, default=0, metavar="SECONDS")
    args = parser.parse_args()
    if args.follow < 0:
        parser.error("--follow must be nonnegative")
    watch(args.payload.resolve(), args.source, read(args.plan)["sources"][args.source], args.follow)


if __name__ == "__main__":
    main()
