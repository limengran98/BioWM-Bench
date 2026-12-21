"""Read the shared, atomically written ACP and CCI coordination records."""

from datetime import datetime, timezone
from errno import EDQUOT, ENOSPC
import json
import os
import socket
import sys
from time import sleep


def fresh_record(path, seconds):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(value["updated_utc"])).total_seconds()
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None
    return value if -15 <= age <= seconds else None


def active_allocation(store):
    value = fresh_record(store / "acp4-status.json", 180)
    if (value and value.get("status") == "running" and value.get("allocated_gpus") == 4
            and value.get("host") and isinstance(value.get("workers"), dict)):
        return value
    return None


def remote_allocation(store):
    active = active_allocation(store)
    return active if active and active["host"] != socket.gethostname() else None


def cci_fold_active(store, name):
    value = fresh_record(store / "cci-h100-status.json", 35)
    return bool(value and name in value.get("folds", {}))


def write_status_record(path, record):
    """Keep the last complete status if shared storage temporarily rejects writes."""
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    attempts = 1 if record["status"] == "running" else 4
    for attempt in range(attempts):
        try:
            temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
            return
        except OSError as error:
            if error.errno not in (ENOSPC, EDQUOT):
                raise
            print(f"WARNING: could not publish {path.name}: {error}", file=sys.stderr, flush=True)
            if attempt + 1 < attempts:
                sleep(5)
