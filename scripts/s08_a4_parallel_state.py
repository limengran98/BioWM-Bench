"""Identify the exact legacy S08 scorer that owns fold 2 on the CCI node."""

import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
REPLAY_SERVICE = "s08-a4-b07-fold-1-parallel-replay"


def owner_identity(payload, stage):
    if (stage / "replay/fold-2.json").exists() or (stage / "primary/fold-1.json").exists():
        return None
    try:
        pid = int((payload.parent / "s08-a4-cci.pid").read_text())
        process = Path("/proc") / str(pid)
        args = process.joinpath("cmdline").read_bytes().split(b"\0")
        _, state = process.joinpath("stat").read_text().rsplit(") ", 1)
        fields = state.split()
        if (process.joinpath("cwd").resolve() == PROJECT and fields[0] not in {"Z", "X"}
                and all(value in args for value in (b"scripts.run_s08_a4", b"--wait", b"B07", os.fsencode(payload)))):
            return pid, fields[19]
    except (OSError, ValueError, IndexError):
        pass
    return None
