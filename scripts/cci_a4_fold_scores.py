"""Save a pair of A4 score lanes and bind each to its immutable inputs."""

from os import fsencode
from pathlib import Path

from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document


def active_scoring(status, payload, module, phases):
    try:
        state = read_document(status)
        if not isinstance(state, dict) or state.get("state", state.get("status")) not in phases:
            return False
        command = (Path("/proc") / str(state["pid"]) / "cmdline").read_bytes().split(b"\0")
        return fsencode(module) in command and fsencode(payload) in command
    except (OSError, KeyError, ValueError):
        return False


def save_paired_fold(root, fold, bindings, measure, check):
    early = root / "paired-folds"
    early.mkdir(exist_ok=True)
    records = {}
    for lane in ("primary", "replay"):
        receipt = early / f"{fold}.{lane}.json"
        binding = bindings[lane]
        if receipt.is_file():
            saved = read_document(receipt)
            if saved["inputs"] != binding:
                raise ValueError(f"A4 {root} {lane} fold {fold} inputs changed after scoring")
            result = saved["metrics"]
        else:
            result = measure(lane)
        check(result)
        if lane == "replay" and result != records["primary"]:
            raise ValueError(f"A4 {root} independent replay differs on fold {fold}")
        write_json(receipt, {"inputs": binding, "metrics": result}, freeze=True)
        records[lane] = result
    for lane, result in records.items():
        output = root / lane
        output.mkdir(exist_ok=True)
        write_json(output / f"fold-{fold}.metrics.json", result, freeze=True)
