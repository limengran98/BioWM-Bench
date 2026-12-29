"""Register the independently replayed S02 follow-up scores in the benchmark artifacts."""

import argparse
import fcntl
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from biowm import s02_observation_update as a4
from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.s02_a4_followup import METHODS, check_comparator, reference
from biowm.s02_benchmark import digest


def publish(payload, batch, method, baseline, matched):
    root = batch if method == "B08" else batch / method
    plan, metrics = a4.verified_method(root, method)
    proof = b08_receipt(batch, plan, metrics) if method == "B08" else read_document(root / "verification.json")
    baseline_spec = read_document(baseline / "run-spec.json")
    if (proof["status"] != "h100_observation_update_replays_verified" or proof["method"] != method
            or proof["reference_lock_sha256"] != digest(batch / "reference-lock.json")
            or proof["run_spec_sha256"] != digest(root / "run-spec.json")
            or plan["baseline_protocol_sha256"] != digest(baseline / "run-spec.json")
            or plan["splits"] != baseline_spec["splits"]):
        raise ValueError(f"S02 A4 {method} protocol does not match its verification receipt")
    for fold, row in metrics.items():
        check_comparator(row, matched[fold], method, fold)
        if any(row[key] != proof["folds"][fold][key]
               for key in ("scores", "scored_windows", "observed_update_windows")):
            raise ValueError(f"S02 A4 {method} receipt differs on fold {fold}")
    output = payload / "runs/S02"
    name = f"a4-observation-update-{method}-h100-v1"
    _, fitted, replay = a4.paths(payload, method)
    for lane, fit, suffix in zip(a4.LANES, (fitted, replay), ("", "-replay"), strict=True):
        with TemporaryDirectory(prefix=".s02-a4-followup-", dir=output) as temp:
            stage = Path(temp) / name
            stage.mkdir()
            copyfile(root / "run-spec.json", stage / "run-spec.json")
            for filename in ("runtime-lock.json", "summary.json"):
                copyfile(root / lane / filename, stage / filename)
            for fold in metrics:
                pointer = stage / f"fold-{fold}.json"
                write_json(pointer, a4.fold_descriptor(payload, baseline, fold))
                if lane == "primary":
                    a4.check_interface(pointer)
                checkpoint = f"{method}.fold-{fold}.pt"
                if digest(fit / checkpoint) != plan["checkpoint_sha256"][lane][fold]:
                    raise ValueError(f"S02 A4 {method} source weight differs on {lane} fold {fold}")
                copyfile(fit / checkpoint, stage / checkpoint)
                filename = f"fold-{fold}.metrics.json"
                copyfile(root / lane / filename, stage / filename)
            target = output / (name + suffix)
            if not target.exists():
                stage.rename(target)
            elif ({path.name for path in target.iterdir()} != {path.name for path in stage.iterdir()}
                  or any(digest(path) != digest(target / path.name) for path in stage.iterdir())):
                raise ValueError(f"Saved S02 A4 evidence differs at {target}")
    write_json(output / f"a4-{method.lower()}-verification.json", proof, freeze=True)
    print(f"Registered S02 A4 {method} on five independently replayed H100 folds", flush=True)


def b08_receipt(batch, plan, metrics):
    scorer = Path(__file__).resolve().parents[1] / "biowm/s02_b08_a4.py"
    score_lock = read_document(batch / "scoring-lock.json")
    reference_sha = digest(batch / "reference-lock.json")
    if score_lock != {"scorer_sha256": digest(scorer), "reference_lock_sha256": reference_sha,
                      "a1_fit_spec_sha256": plan["a1_fit_spec_sha256"]}:
        raise ValueError("S02 B08 scoring inputs or code differ from the locked run")
    scores = [row["scores"] for row in metrics.values()]
    gains = [row["model"]["update_gain"] for row in scores]
    deltas = [row["model"]["update_gain"] - row["persistence"]["update_gain"] for row in scores]
    macro = {key: mean(row["model"][key] for row in scores) for key in ("frozen", "updated", "update_gain")}
    macro.update(fold_sample_sd=stdev(gains), folds_improved=sum(gain > 0 for gain in gains),
                 wins_vs_persistence={key: sum(row["model"][key] < row["persistence"][key] for row in scores)
                                      for key in ("frozen", "updated")},
                 gain_over_persistence=mean(deltas), gain_over_persistence_sample_sd=stdev(deltas))
    return {"source": "S02", "task": "A4", "variant": a4.VARIANT, "method": "B08",
            "status": "h100_observation_update_replays_verified", "fold_macro": macro,
            "reference_lock_sha256": reference_sha, "scoring_lock_sha256": digest(batch / "scoring-lock.json"),
            "run_spec_sha256": digest(batch / "run-spec.json"),
            "folds": {fold: {key: row[key] for key in ("scores", "scored_windows", "observed_update_windows", "rng")}
                      for fold, row in metrics.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--method", choices=(*METHODS, "B08"), action="append", required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    root = payload / "pilot-runs/S02"
    requested = tuple(dict.fromkeys(args.method))
    batches = {"a4-followup-h100-v1": tuple(method for method in requested if method in METHODS),
               "a4-b08-matched-noise-v1": ("B08",) if "B08" in requested else ()}
    for directory, methods in batches.items():
        if not methods:
            continue
        batch = root / directory
        with (batch / ".publish.lock").open("a") as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            baseline, _, _ = a4.paths(payload, methods[0])
            matched = reference(payload, batch, baseline, read_document(baseline / "run-spec.json")["splits"])
            for method in methods:
                publish(payload, batch, method, baseline, matched)


if __name__ == "__main__":
    main()
