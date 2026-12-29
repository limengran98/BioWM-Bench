"""Restore S13 from its public Dryad v7 bundle and verify the pinned raw archive."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from acquire_share import atomic_json, local_checksum, verify


VERSION_BUNDLE = "https://datadryad.org/api/v2/versions/227048/download"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recover(payload, bundle, item):
    raw = payload / "data/raw/S13"
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / item["name"]
    if item["name"] != "raw_data.zip":
        raise ValueError("The S13 recovery plan must pin raw_data.zip")
    with ZipFile(bundle) as archive:
        entries = [entry for entry in archive.infolist()
                   if not entry.is_dir() and PurePosixPath(entry.filename).name == item["name"]]
        if len(entries) != 1 or entries[0].file_size != item["bytes"]:
            raise ValueError("The Dryad bundle does not contain the pinned S13 archive")
        member = entries[0]
        with TemporaryDirectory(prefix=".s13-recovery-", dir=raw) as temporary:
            staged = Path(temporary) / target.name
            with archive.open(member) as source, staged.open("wb") as output:
                copyfileobj(source, output, length=8 * 1024 * 1024)
            sha256 = verify(staged, item)
            if sha256 is None:
                raise ValueError("S13 raw_data.zip differs from the official v7/v9 pin")
            with ZipFile(staged) as inner:
                bad = inner.testzip()
                if bad is not None:
                    raise ValueError(f"S13 ZIP member CRC failed: {bad}")
                crc_members = len(inner.infolist())
            if target.exists():
                if verify(target, item) != sha256:
                    raise ValueError(f"The existing S13 archive differs at {target}")
            else:
                staged.rename(target)
    return target, {
        "file": item["name"], "bytes": item["bytes"], "sha256": sha256, "upstream_checksum": item["upstream_checksum"],
        "zip_members_crc_verified": crc_members, "bundle_member": member.filename,
        "bundle_sha256": local_checksum(bundle, "sha256:")[0], "bundle_bytes": bundle.stat().st_size,
    }


def publish(payload, plan, bundle):
    source = plan["sources"]["S13"]
    item, = source["files"]
    manifests = payload / "data/manifests"
    path = manifests / "S13.json"
    previous = read(path)
    if (previous["schema"], previous["source_id"]) != ("biowm-source-acquisition-v1", "S13"):
        raise ValueError("The S13 manifest does not identify the original acquisition")
    target, evidence = recover(payload, bundle, item)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger = payload / "acquisition-status.json"
    entries = read(ledger)
    entry = {"bytes": item["bytes"], "status": "downloaded", "sha256": evidence["sha256"], "path": str(target)}
    entries[f"S13/{item['name']}"] = {**entry, "recovery_url": VERSION_BUNDLE}
    atomic_json(ledger, entries)
    atomic_json(path, {**previous, "acquisition_status": "acquired", "verified_files": 1, "planned_files": 1,
                       "verified_bytes": item["bytes"], "planned_bytes": item["bytes"], "partial_bytes": 0,
                       "reason": None, "access": None,
                       "files": [{**entry, "file": item["name"], "upstream_url": item["url"],
                                  "recovery_url": VERSION_BUNDLE}]})
    receipt = manifests / "S13.completion-verification.json"
    atomic_json(receipt, {"source": "S13", "status": "acquired", "verified_utc": stamp, "verified_files": 1,
                          "verified_bytes": item["bytes"], "recovery_url": VERSION_BUNDLE, "files": [evidence]})
    print(f"S13 raw_data.zip verified at {target} ({evidence['sha256']})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/acquisition.json"))
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    payload = args.store.resolve() / "payload"
    with (payload / ".acquisition.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(payload, read(args.plan), args.bundle.resolve())


if __name__ == "__main__":
    main()
