"""Acquire planned BioWM source archives with verified local reuse and resume."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from threading import BoundedSemaphore
from contextlib import nullcontext
from urllib.parse import urlsplit

from transfer_ranges import download_ranges


PROJECT = Path(__file__).resolve().parents[1]


def index_reuse(root, names):
    """Index candidate filenames in common share folders without reading data."""
    matches = defaultdict(list)
    root = root.resolve()
    for folder, directories, files in os.walk(root):
        path = Path(folder)
        relative = path.relative_to(root)
        depth = len(relative.parts)
        directories[:] = [name for name in directories if not name.startswith(".")]
        if depth == 0:
            directories[:] = [name for name in directories
                              if not (name.startswith("L") and name[1:].isdigit()) or name == PROJECT.parent.name]
        if depth >= 4:
            directories.clear()
        for name in names.intersection(files):
            matches[name].append(path / name)
    return matches


def local_checksum(path, expected):
    algo, _, _ = (expected or "sha256:").partition(":")
    sha = hashlib.sha256()
    check = hashlib.new("sha1" if algo == "git-blob" else algo)
    if algo == "git-blob":
        check.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
            if algo != "sha256":
                check.update(block)
    return sha.hexdigest(), sha.hexdigest() if algo == "sha256" else check.hexdigest()


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return None
    expected = item.get("upstream_checksum")
    sha, published = local_checksum(path, expected)
    if expected and published.lower() != expected.split(":", 1)[1].lower():
        return None
    return sha


def transfer_file(url, output, size, limiter, *, resume=False):
    command = ["curl", "--fail", "--silent", "--show-error", "--location", "--max-redirs", "10",
               "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "35",
               "--speed-time", "70", "--speed-limit", "5000", "--output", str(output),
               "--max-filesize", str(size)]
    if resume:
        command.extend(["--continue-at", "-"])
    with limiter if limiter is not None else nullcontext():
        return subprocess.run([*command, url], capture_output=True, text=True)


def retry_without_range(url, target, partial, item, limiter):
    """Try a full response separately when the server rejects byte ranges."""
    restart = partial.with_name(partial.name + ".restart")
    result = transfer_file(url, restart, item["bytes"], limiter)
    sha = verify(restart, item)
    if sha:
        restart.replace(target)
        partial.unlink(missing_ok=True)
        return sha, None
    size = restart.stat().st_size if restart.is_file() else 0
    if partial.stat().st_size < size < item["bytes"]:
        restart.replace(partial)
    restart.unlink(missing_ok=True)
    if size == item["bytes"]:
        return None, "Full response failed the published checksum"
    error = result.stderr.strip().splitlines()
    return None, error[-1] if error else "Full response ended before the published byte count"


def acquire(item, target, reused, limiter=None, range_threads=1):
    if (PROJECT / "persistent" / "DOWNLOADS_STOPPED.json").exists():
        return {"status": "paused_by_user", "reason": "Downloads stopped for backup"}
    target.parent.mkdir(parents=True, exist_ok=True)
    sha = verify(target, item)
    if sha:
        return {"status": "present", "path": str(target), "sha256": sha}
    if target.exists() or target.is_symlink():
        return {"status": "error", "reason": "Existing destination differs from manifest"}
    for candidate in reused:
        expected = item.get("upstream_checksum")
        if not expected and not target.name.startswith(("GSE", "elife-")):
            continue
        sha = verify(candidate, item)
        if sha:
            return {"status": "reused", "path": str(candidate), "sha256": sha}
    partial = target.with_name(target.name + ".part")
    restart = partial.with_name(partial.name + ".restart")
    sha = verify(restart, item)
    if sha:
        restart.replace(target)
        partial.unlink(missing_ok=True)
        return {"status": "downloaded", "path": str(target), "sha256": sha}
    errors = []
    if partial.exists() and partial.stat().st_size == item["bytes"]:
        sha = verify(partial, item)
        if sha:
            partial.replace(target)
            return {"status": "downloaded", "path": str(target), "sha256": sha}
        partial.unlink()
    if partial.exists() and partial.stat().st_size > item["bytes"]:
        raise ValueError(f"Staged file is larger than the archive: {partial}")
    if range_threads > 1 and item["bytes"] >= 256 * 1024 * 1024:
        threads = range_threads * 3 if item["bytes"] >= 10 * 1024**3 else range_threads
        sha, blocked = download_ranges(item, target, partial, verify, limiter, threads)
        if sha:
            return {"status": "downloaded", "path": str(target), "sha256": sha}
        if blocked:
            return {"status": "error", "reason": blocked,
                    "partial_bytes": partial.stat().st_size if partial.exists() else 0}
    for url in [item["url"], *item.get("alternatives", [])]:
        if urlsplit(url).scheme != "https":
            raise ValueError("download URLs must use HTTPS")
        failures = 0
        while failures < 3:
            prior_size = partial.stat().st_size if partial.exists() else 0
            result = transfer_file(url, partial, item["bytes"], limiter, resume=prior_size > 0)
            current_size = partial.stat().st_size if partial.exists() else 0
            if current_size == item["bytes"]:
                sha = verify(partial, item)
                if sha:
                    partial.replace(target)
                    return {"status": "downloaded", "path": str(target), "sha256": sha}
                raise ValueError(f"Published checksum mismatch: {partial}")
            if current_size > prior_size:
                failures = 0
                continue
            error = result.stderr.strip().splitlines()
            if error or result.returncode:
                errors.append(error[-1] if error else f"curl exit {result.returncode}")
            else:
                errors.append("Server returned no additional bytes")
            if prior_size and (result.returncode == 33 or (result.returncode == 22 and error and "416" in error[-1])):
                sha, reason = retry_without_range(url, target, partial, item, limiter)
                if sha:
                    return {"status": "downloaded", "path": str(target), "sha256": sha}
                errors.append(reason)
                break
            if result.returncode not in (0, 18, 28, 35, 52, 56) and not (
                result.returncode == 22 and any(code in (error[-1] if error else "")
                                                for code in ("429", "500", "502", "503", "504"))
            ):
                break
            failures += 1
            if failures < 3:
                time.sleep(2 ** failures)
    return {"status": "error", "reason": "; ".join(dict.fromkeys(errors)),
            "partial_bytes": partial.stat().st_size if partial.exists() else 0}


def atomic_text(path, content):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def destinations(plan, payload):
    batches = []
    for sid, source in plan["sources"].items():
        destination = payload / "data" / "raw" / sid
        if source["files"]:
            batches.append([(sid, item, destination) for item in source["files"]])
    for item in plan["pretrained"]:
        mid = item["method"]
        batches.append([(mid, item, payload / "models" / "pretrained" / mid)])
    for transfer_round in zip_longest(*batches):
        for transfer in transfer_round:
            if transfer is not None:
                yield transfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--connections", type=int, help="global download connection limit")
    parser.add_argument("--range-threads", type=int, default=1)
    parser.add_argument("--reuse-root", type=Path, default=Path("/data/share"))
    parser.add_argument("--reuse-index", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or (args.connections is not None and args.connections < 1) or args.range_threads < 1:
        parser.error("worker and connection counts must be positive")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    payload = args.payload.resolve()
    payload.mkdir(parents=True, exist_ok=True)
    with (payload / ".acquisition.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_acquisition(args, plan, payload)


def run_acquisition(args, plan, payload):
    specs = list(destinations(plan, payload))
    basenames = {Path(item["name"]).name for _, item, _ in specs}
    if args.reuse_index and args.reuse_index.exists():
        reused = {key: [Path(path) for path in values] for key, values in
                  json.loads(args.reuse_index.read_text(encoding="utf-8")).items()}
    else:
        reused = index_reuse(args.reuse_root, basenames)

    state_path = payload / "acquisition-status.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    limiter = BoundedSemaphore(args.connections or args.workers)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for ident, item, dest in specs:
            name = Path(item["name"])
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"unsafe archive name {name}")
            key = f"{ident}/{name}"
            old = state.get(key, {})
            if old.get("status") in ("downloaded", "present", "reused") and old.get("sha256"):
                known = Path(old["path"])
                if known.is_file() and known.stat().st_size == item["bytes"]:
                    continue
            jobs[pool.submit(acquire, item, dest / name, reused.get(name.name, []),
                             limiter, args.range_threads)] = (key, item)
        for future in as_completed(jobs):
            key, item = jobs[future]
            try:
                result = future.result()
            except (OSError, ValueError) as error:
                result = {"status": "error", "reason": str(error)}
            state[key] = {"bytes": item["bytes"], **result}
            atomic_json(state_path, state)
            print(f"{key}: {result['status']} {result.get('reason', '')}", flush=True)
    complete = sum(entry["status"] in ("downloaded", "present", "reused") for entry in state.values())
    print(f"{complete}/{len(specs)} files verified", flush=True)
    return int(complete != len(specs))


if __name__ == "__main__":
    sys.exit(main())
