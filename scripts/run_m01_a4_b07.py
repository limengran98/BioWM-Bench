"""Recheck M01 B07 on the matched origin-reveal protocol using frozen A1 fits."""

import argparse
import fcntl
from pathlib import Path

from biowm.evidence import read_document
from biowm.prefix_models import load_frozen
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from scripts import run_m01_a4


def run(payload):
    runs = payload / "runs/M01"
    baseline = runs / "a1-sfp1-v1"
    candidate = payload / "pilot-runs/M01/a4-origin-frame-h100-v1"
    reference = candidate / "persistence"
    proof = runs / "a4-persistence-verification.json"
    registry = Registry.load()
    _, groups, assignments, frame = load_frozen(registry, baseline, payload / "data/manifests/M01.json")

    with (candidate / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = read_document(proof)
        plan = read_document(reference / "run-spec.json")
        identity = tuple(receipt[key] for key in ("source", "task", "method", "status"))
        if (identity != ("M01", "A4", "persistence", "h100_observation_update_replays_verified")
                or receipt["run_spec_sha256"] != digest(reference / "run-spec.json")
                or set(receipt["folds"]) != set(plan["splits"])
                or plan["a1_named_splits"] != assignments or plan["reveal_minutes"] != frame
                or plan["baseline_protocol_sha256"] != digest(baseline / "run-spec.json")):
            raise ValueError("M01 B07 requires the accepted same-origin persistence protocol")
        common = {name: value for name, value in plan.items() if name != "methods"}
        common["scoring_code_sha256"][Path(__file__).name] = digest(Path(__file__))
        run_m01_a4.score_method(payload, candidate, baseline, groups, registry, common, reference,
                                 receipt["folds"], proof, "B07")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    run(parser.parse_args().payload.resolve())


if __name__ == "__main__":
    main()
