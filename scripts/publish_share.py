"""Publish verified archives and per-source acquisition manifests to shared storage."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

from acquire_share import atomic_json, atomic_text, destinations, local_checksum

VERIFIED = {"downloaded", "present", "reused"}


def publish_file(src, target, checksum):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if target.is_file() and local_checksum(target, None)[0] == checksum:
            return
        raise FileExistsError(f"Different file already exists: {target}")
    part = target.with_name(target.name + ".publish.part")
    digest = hashlib.sha256()
    with src.open("rb") as original, part.open("wb") as out:
        for block in iter(lambda: original.read(8 * 1024 * 1024), b""):
            out.write(block)
            digest.update(block)
    if digest.hexdigest() != checksum:
        raise ValueError(f"Staged file changed: {src}")
    if local_checksum(part, None)[0] != checksum:
        raise ValueError(f"Shared copy checksum failed: {target}")
    part.replace(target)


def file_identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def staged_bytes(paths, expected):
    """Count distinct byte offsets in retained prefixes and resumable ranges."""
    def length(file):
        try:
            return file.stat().st_size
        except FileNotFoundError:
            return 0

    offsets = []
    for path in paths:
        for suffix in (".part", ".part.restart"):
            size = length(path.with_name(path.name + suffix))
            if 0 < size <= expected:
                offsets.append((0, size))
        directory = path.with_name(path.name + ".part.ranges")
        for part in directory.glob("*.segment"):
            first, _, last = part.stem.partition("_")
            if first.isdecimal() and last.isdecimal():
                start, end = int(first), int(last)
                size = length(part)
                if 0 <= start <= end < expected and 0 < size <= end - start + 1:
                    offsets.append((start, start + size))
    cursor = covered = 0
    for start, stop in sorted(offsets):
        covered += max(0, stop - max(cursor, start))
        cursor = max(cursor, stop)
    return covered


def render_progress(summary):
    files = summary["file_progress"]
    planned = files["planned_bytes"]
    verified = files["verified_bytes"]
    partial = files["partial_bytes"]
    written = verified + partial
    ratio = written / planned if planned else 0
    cells, fraction = divmod(min(320, int(320 * ratio)), 8)
    bar = "█" * cells + " ▏▎▍▌▋▊▉"[fraction: fraction + 1].strip()
    bar = bar.ljust(40, "░")
    stamp = datetime.fromisoformat(summary["updated_utc"]).astimezone().isoformat(timespec="seconds")
    lines = [f"BioWM-Bench · 下载总进度 · {stamp}",
             f"[{bar}] {100 * ratio:.2f}%  {written / 1e9:.2f} / {planned / 1e9:.2f} GB",
             f"已校验 {verified / 1e9:.2f} GB，共 {files['verified_files']:,} / {files['planned_files']:,} 个文件。",
             f"已写入待校验 {partial / 1e9:.2f} GB。总进度以已核定大小的主包和模型文件为分母。"]
    if summary["unavailable_sources"]:
        ids = "、".join(sorted(summary["unavailable_sources"]))
        lines.append(f"实测主包待取得 {ids}。")
    if summary["partial_scope_sources"]:
        ids = "、".join(sorted(summary["partial_scope_sources"]))
        lines.append(f"按公开子集计入 {ids}，完整覆盖待核。")
    return "\n".join(lines) + "\n"


def prepare(staging, target, plan, publish, placement=None):
    placement = placement or ("shared" if publish else "staging")
    for child in ("data/raw", "data/processed", "data/manifests", "models/pretrained", "models/checkpoints"):
        (target / child).mkdir(parents=True, exist_ok=True)
    state = json.loads((staging / "acquisition-status.json").read_text(encoding="utf-8"))
    supplemental = staging / "acquisition-supplemental.json"
    if supplemental.is_file():
        extra = json.loads(supplemental.read_text(encoding="utf-8"))
        for key, entry in extra.items():
            if state.get(key, {}).get("status") not in VERIFIED:
                state[key] = entry
    receipt = target / "data" / "manifests" / "publication-receipt.json"
    previous = json.loads(receipt.read_text(encoding="utf-8")) if publish and receipt.is_file() else {}
    published = {}
    grouped = {sid: [] for sid in plan["sources"]}
    weights = []
    totals = {"planned_files": 0, "verified_files": 0, "planned_bytes": 0,
              "verified_bytes": 0, "partial_bytes": 0}
    for sid, item, directory in destinations(plan, target):
        name = Path(item["name"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"Unsafe archive name {name}")
        key = f"{sid}/{name}"
        entry = dict(state.get(key, {"status": "pending"}))
        totals["planned_files"] += 1
        totals["planned_bytes"] += item["bytes"]
        if entry["status"] in VERIFIED:
            src = Path(entry["path"])
            if not src.is_file() or src.stat().st_size != item["bytes"]:
                raise FileNotFoundError(f"Verified archive no longer matches size: {src}")
            if publish and entry["status"] != "reused" and src != directory / name:
                archive = directory / name
                record = previous.get(key, {})
                if (record.get("sha256") != entry["sha256"] or not archive.is_file()
                        or record.get("identity") != file_identity(archive)):
                    publish_file(src, archive, entry["sha256"])
                published[key] = {"sha256": entry["sha256"], "identity": file_identity(archive)}
                entry["path"] = str(archive)
            totals["verified_files"] += 1
            totals["verified_bytes"] += item["bytes"]
        elif not publish:
            locations = [directory / name, staging / ".supplemental-parts" / directory.relative_to(target) / name]
            if sid == "O09":
                locations.extend(staging / lane / name for lane in (".tahoe-lane", ".tahoe-range-lane", ".tahoe-xet"))
            entry["partial_bytes"] = staged_bytes(locations, item["bytes"])
            totals["partial_bytes"] += entry["partial_bytes"]
        row = {**entry, "file": item["name"], "bytes": item["bytes"], "upstream_url": item["url"]}
        if sid in grouped:
            grouped[sid].append(row)
        else:
            weights.append({"method_id": sid, **row})

    counts = {}
    unavailable = {}
    partial_scopes = {}
    for sid, source in plan["sources"].items():
        files = grouped[sid]
        ok = sum(row["status"] in VERIFIED for row in files)
        status = source["state"] if not files else "acquired" if ok == len(files) else "incomplete"
        counts[status] = counts.get(status, 0) + 1
        if status == "unavailable":
            unavailable[sid] = {"reason": source.get("reason"), **source.get("access", {})}
        if source.get("variant") == "known_subset":
            partial_scopes[sid] = {"reason": source.get("reason", source.get("scope")),
                                   **source.get("access", {})}
        atomic_json(target / "data" / "manifests" / f"{sid}.json", {
            "schema": "biowm-source-acquisition-v1", "source_id": sid,
            "acquisition_status": status, "placement": placement,
            "sized_variant": source.get("variant"), "scope": source.get("scope"),
            "reason": source.get("reason"), "access": source.get("access"),
            "verified_files": ok, "planned_files": len(files),
            "verified_bytes": sum(row["bytes"] for row in files if row["status"] in VERIFIED),
            "planned_bytes": sum(row["bytes"] for row in files),
            "partial_bytes": sum(row.get("partial_bytes", 0) for row in files), "files": files
        })
    if publish:
        atomic_json(receipt, published)
    summary = {
        "updated_utc": datetime.now(timezone.utc).isoformat(), "placement": placement,
        "root": str(target), "counts": counts, "unavailable_sources": unavailable,
        "partial_scope_sources": partial_scopes, "file_progress": totals, "weights": weights
    }
    manifest_dir = target / "data" / "manifests"
    atomic_json(manifest_dir / "acquisition-summary.json", summary)
    atomic_text(manifest_dir / "progress.txt", render_progress(summary))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--staging", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staging-manifests", action="store_true")
    mode.add_argument("--local-manifests", action="store_true", help="refresh manifests for an in-place persistent payload")
    mode.add_argument("--target", type=Path, help="publish to an alternate persistent directory")
    parser.add_argument("--follow", type=int, metavar="SECONDS", help="repeat when new files are verified")
    args = parser.parse_args()
    if args.follow is not None and (args.follow < 1 or args.staging_manifests or args.local_manifests):
        parser.error("--follow requires publication and a positive interval")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    stage = args.staging.resolve()
    if args.staging_manifests or args.local_manifests:
        placement = "persistent" if args.local_manifests else "staging"
        print(json.dumps(prepare(stage, stage, plan, False, placement), ensure_ascii=False))
        return
    if args.target is None and not plan.get("publish_to_share", True):
        return 3
    dest = (args.target or Path(plan["root"])).resolve()
    placement = "persistent" if args.target else "shared"
    key = hashlib.sha256(str(dest).encode()).hexdigest()[:16]
    with (stage / f".publication-{key}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = stage / "acquisition-status.json"
        published_mtime = None
        while True:
            modified = state.stat().st_mtime_ns
            if modified != published_mtime:
                try:
                    counts = prepare(stage, dest, plan, True, placement)
                except OSError as exc:
                    if args.follow is None:
                        raise
                    print(f"{datetime.now(timezone.utc).isoformat()} {exc}", flush=True)
                else:
                    print(json.dumps(counts, ensure_ascii=False), flush=True)
                    published_mtime = modified
            if args.follow is None:
                break
            time.sleep(args.follow)


if __name__ == "__main__":
    sys.exit(main())
