"""Replay M01 B08 with a common evaluation random stream across views."""

import argparse
import fcntl
from pathlib import Path

from biowm import m07_b08_a4
from biowm.bergen_benchmark import EPOCHS, SEED
from biowm.evidence import read_document
from biowm.prefix_models import BATCH_SIZE, load_frozen
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from scripts import run_m01_a4


def run(payload):
    method = "B08"
    runs = payload / "runs/M01"
    baseline = runs / "a1-sfp1-v1"
    candidate = payload / "pilot-runs/M01/a4-origin-frame-h100-v1"
    reference = candidate / "persistence"
    proof = runs / "a4-persistence-verification.json"
    registry = Registry.load()
    _, groups, assignments, frame = load_frozen(registry, baseline, payload / "data/manifests/M01.json")
    fit = read_document(runs / f"a1-sfp1-{method}-h100-v1/run-spec.json")
    if tuple(fit["training"][key] for key in ("seed", "batch_size", "epochs")) != (SEED, BATCH_SIZE, EPOCHS):
        raise ValueError("M01 B08 training random draws do not match the pinned fit")
    with (candidate / ".lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        acceptance = read_document(proof)
        reference_plan = read_document(reference / "run-spec.json")
        if (tuple(acceptance[key] for key in ("source", "task", "method", "status")) != (
                "M01", "A4", "persistence", "h100_observation_update_replays_verified")
                or acceptance["run_spec_sha256"] != digest(reference / "run-spec.json")
                or reference_plan["a1_named_splits"] != assignments or reference_plan["reveal_minutes"] != frame
                or reference_plan["baseline_protocol_sha256"] != digest(baseline / "run-spec.json")):
            raise ValueError("M01 B08 requires the accepted same-origin persistence protocol")
        common = {name: value for name, value in reference_plan.items() if name != "methods"}
        scripts = Path(__file__), Path(m07_b08_a4.__file__)
        common["scoring_code_sha256"] = {**common["scoring_code_sha256"], **{p.name: digest(p) for p in scripts}}
        common["rng_policy"] = "Restore A1's post-training random stream and share all evaluation draws across views."
        run_m01_a4.score_method(payload, candidate, baseline, groups, registry, common, reference,
                                acceptance["folds"], proof, method)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    run(parser.parse_args().payload.resolve())


if __name__ == "__main__":
    main()
