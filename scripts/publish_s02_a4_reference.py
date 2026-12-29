"""Index the H100 persistence comparator shared by the S02 A4 model runs."""

import argparse
import fcntl
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.s02_benchmark import digest
from biowm.s02_observation_update import LANES, METHODS, VARIANT, verified_method


def reference_fold(row):
    scores = row["scores"]["persistence"]
    fields = {name: {**field, "scores": field["scores"]["persistence"]} for name, field in row["fields"].items()}
    return {"fold": row["fold"], "fold_update_gain": {"persistence": scores["update_gain"]}, "scores": scores,
            "fields": fields, "scored_windows": row["scored_windows"],
            "observed_update_windows": row["observed_update_windows"]}


def publish(payload):
    batch = payload / "pilot-runs/S02/a4-observation-update-v1"
    output = payload / "runs/S02"
    acceptance = output / "a4-acceptance.json"
    if read_document(acceptance)["status"] != "h100_observation_update_replays_verified":
        raise ValueError("S02 A4 persistence requires the accepted paired model evidence")
    model_runs = [verified_method(batch / method, method) for method in METHODS]
    spec, source = model_runs[0]
    folds = {fold: reference_fold(row) for fold, row in source.items()}
    for other_spec, other in model_runs[1:]:
        if (other_spec["baseline_protocol_sha256"] != spec["baseline_protocol_sha256"] or
                {fold: reference_fold(row) for fold, row in other.items()} != folds):
            raise ValueError("S02 A4 models did not share exactly the same persistence inputs and scores")
    model_name = f"a4-observation-update-{METHODS[0]}-h100-v1"
    name = "a4-observation-update-persistence-h100-v1"
    for lane, suffix in zip(LANES, ("", "-replay"), strict=True):
        with TemporaryDirectory(prefix=".s02-a4-reference-", dir=batch) as tmp:
            staged = Path(tmp) / name
            staged.mkdir()
            write_json(staged / "run-spec.json", {
                "source": "S02", "task": "A4", "variant": VARIANT, "version": spec["version"],
                "conversion": spec["conversion"], "methods": ["persistence"], "splits": spec["splits"],
                "baseline_protocol_sha256": spec["baseline_protocol_sha256"], "reveal_minutes": spec["reveal_minutes"],
                "model_acceptance_sha256": digest(acceptance), "policy": "Carry the latest available reporter forward.",
                "metric": spec["metric"],
            })
            for fold, row in folds.items():
                copyfile(output / f"{model_name}{suffix}" / f"fold-{fold}.json", staged / f"fold-{fold}.json")
                write_json(staged / f"persistence.fold-{fold}.metrics.json", row)
            copyfile(batch / METHODS[0] / lane / "runtime-lock.json", staged / "runtime-lock.json")
            write_json(staged / "summary.json", {"source": "S02", "task": "A4", "variant": VARIANT,
                                                "methods": ["persistence"],
                                                "folds": {fold: row["fold_update_gain"] for fold, row in folds.items()}})
            target = output / f"{name}{suffix}"
            if not target.exists():
                staged.rename(target)
            elif ({p.name for p in staged.iterdir()} != {p.name for p in target.iterdir()} or
                  any(digest(p) != digest(target / p.name) for p in staged.iterdir())):
                raise ValueError(f"Saved S02 A4 persistence evidence differs at {target}")
    print("Indexed matched S02 A4 persistence on all five H100 folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    with (payload / "pilot-runs/S02/a4-observation-update-v1/.reference-publish.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(payload)


if __name__ == "__main__":
    main()
