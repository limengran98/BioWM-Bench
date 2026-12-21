#!/usr/bin/env python3
"""Recreate the disposable runtime cache from the persistent local archive."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
PERSISTENT = PROJECT / "persistent"
EXPECTED = "4b4d9a54155c37da23a878123478ee5b9c0106926b144363bfae96a4099138a8"
ORIGINAL = Path("/tmp/biowm-share")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rebase_cache(runtime, cache):
    old, new = str(ORIGINAL), str(cache)
    for directory, subdirs, files in os.walk(runtime, followlinks=False):
        for path in (Path(directory) / name for name in [*subdirs, *files]):
            if path.is_symlink():
                target = os.readlink(path)
                if target.startswith(old + "/"):
                    path.unlink()
                    path.symlink_to(target.replace(old, new, 1))
            elif path.is_file() and (path.suffix == ".pth" or path.parent.name == "bin"):
                if path.stat().st_size < 1024**2:
                    data = path.read_bytes()
                    if b"\0" not in data and old.encode() in data:
                        path.write_bytes(data.replace(old.encode(), new.encode()))


def restore_runtime(cache, runtime):
    archive = PERSISTENT / "BIOWM_RUNTIME.tar.gz"
    if sha256(archive) != EXPECTED:
        raise RuntimeError("BIOWM_RUNTIME.tar.gz SHA-256 mismatch")
    with tempfile.TemporaryDirectory(prefix=".runtime-unpack-", dir=cache) as staging:
        subprocess.run(["tar", "-xzf", str(archive), "-C", staging, "--no-same-owner", "--same-permissions"],
                       check=True)
        fresh = Path(staging) / "runtime"
        if not fresh.is_dir():
            raise RuntimeError("Runtime archive has no runtime directory")
        if cache != ORIGINAL:
            rebase_cache(fresh, cache)
        marker = {"archive_sha256": EXPECTED, "cache_root": str(cache)}
        (fresh / ".persistent-archive.json").write_text(json.dumps(marker))
        if os.geteuid() == 0:
            owner = PROJECT.stat()
            for directory, subdirs, files in os.walk(fresh, followlinks=False):
                os.chown(directory, owner.st_uid, owner.st_gid)
                for name in [*subdirs, *files]:
                    os.chown(Path(directory) / name, owner.st_uid, owner.st_gid, follow_symlinks=False)
        fresh.rename(runtime)


def prepare(cache):
    if cache.is_symlink():
        raise RuntimeError("Cache root must be a real directory")
    cache.mkdir(parents=True, exist_ok=True)
    runtime = cache / "runtime"
    with (cache / ".persistent-bootstrap.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if runtime.is_symlink():
            raise RuntimeError("Runtime cache must be a real directory")
        if not runtime.exists():
            restore_runtime(cache, runtime)

        storage = PERSISTENT / "biowm-share"
        durable = storage / "payload"
        if not durable.is_dir():
            raise RuntimeError(f"Persistent payload missing: {durable}")
        for item in storage.iterdir():
            if item.name == "runtime" or item.name.startswith("."):
                continue
            alias = cache / item.name
            if not os.path.lexists(alias):
                alias.symlink_to(item, target_is_directory=item.is_dir())
        return runtime, durable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=ORIGINAL)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--python", choices=("base", "cpa", "gears", "mioflow", "state", "txpert"), default="base")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    cache = options.cache_root.absolute()
    runtime, payload = prepare(cache)
    if options.prepare_only:
        print(json.dumps({"runtime": str(runtime), "payload": str(payload), "cache_recoverable": True}))
        return

    conda = Path(os.environ.get("BIOWM_CONDA_ROOT", PROJECT.parent / "miniconda3")).expanduser()
    if options.python == "base":
        local_base = conda / "envs" / "ops-reporter" / "bin" / "python"
        default_base = local_base if local_base.is_file() else Path(sys.executable)
        executable = Path(os.environ.get("BIOWM_BASE_PYTHON", default_base)).expanduser()
    else:
        executable = runtime / options.python / "bin" / "python"
    if not executable.is_file():
        raise RuntimeError(f"Runtime Python missing: {executable}")

    temporary = cache / "tmp"
    temporary.mkdir(exist_ok=True)
    os.environ.update(BIOWM_PAYLOAD=str(payload), PYTHONDONTWRITEBYTECODE="1",
                      MPLCONFIGDIR=str(cache / "matplotlib-cache"), TMPDIR=str(temporary))
    paths = [str(PROJECT), str(runtime / "trajectory")]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    if options.python == "txpert":
        libraries = [conda / "pkgs" / "libexpat-2.8.5-hd2095e1_0" / "lib",
                     conda / "pkgs" / "openssl-3.6.5-h781a0a9_0" / "lib",
                     conda / "envs" / "ops-image" / "lib", conda / "lib"]
        paths = [str(path) for path in libraries if path.is_dir()]
        if os.environ.get("LD_LIBRARY_PATH"):
            paths.append(os.environ["LD_LIBRARY_PATH"])
        if paths:
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    command = options.command
    if command and command[0] == "--":
        command = command[1:]
    os.chdir(PROJECT)
    os.execv(str(executable), [str(executable), "-B", *(command or ["-m", "biowm", "validate"])])


if __name__ == "__main__":
    main()
