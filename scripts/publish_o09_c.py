"""Publish independently replayed Tahoe feedback models as formal Task C evidence."""

import argparse
import fcntl
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.interfaces import SplitMember, validate_splits
from biowm.o02_benchmark import file_sha256
from biowm.o09_adapter import FEEDBACK_CONVERSION, FEEDBACK_VARIANT, ORIGIN, VERSION, adapter


RUNS = {"B11": ("c11-cpa-fixed-reveal-v1", "h100_cpa_task_c_replays_verified"),
        "B13": ("c13-state-fixed-reveal-v1", "h100_state_task_c_replays_verified")}
PARTITIONS = {"train": 32, "feedback_1": 16, "feedback_2": 16, "test": 16, "retention": 16}


def checked_run(root, method, status, frozen_hash, plates):
    first, replay = root / "primary", root / "replay"
    receipt = read_document(root / "verification.json")
    summary = read_document(first / "summary.json")
    fit = read_document(first / "fit-spec.json")
    runtime = read_document(first / "runtime-lock.json")
    if ((receipt["source"], receipt["task"], receipt["variant"], receipt["method"], receipt["status"]) !=
            ("O09", "C", FEEDBACK_VARIANT, method, status) or receipt["frozen_membership_sha256"] != frozen_hash or
            set(receipt["folds"]) != plates or set(summary["folds"]) != plates or
            fit["input_spec_sha256"] != file_sha256(root / "input-spec.json") or
            runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]):
        raise ValueError(f"Expected the frozen Tahoe C H100 evidence for {method}")
    for name in ("summary.json", "fit-spec.json", "runtime-lock.json"):
        if (first / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Tahoe C replay differs in {method} {name}")
    for plate, policies in summary["folds"].items():
        metric, weight = f"{plate}.metrics.json", f"{plate}.pt"
        if (policies != receipt["folds"][plate]["query_budget_auc"] or
                set(policies) != {"cumulative_residual", "frozen"} or
                (first / metric).read_bytes() != (replay / metric).read_bytes() or
                not equal_checkpoint(first / weight, replay / weight)):
            raise ValueError(f"Tahoe C replay differs in {method} {plate}")
    return summary


def check_interface(pointer):
    dataset = adapter()
    card = dataset.task_card(pointer, "C", FEEDBACK_VARIANT)
    if (card.feedback_or_selection["reveal_order"] != ("feedback_1", "feedback_2") or
            card.metric_options["feedback_budgets"] != (0, 1, 2)):
        raise ValueError("Tahoe C adapter differs from the frozen feedback budget")
    members = []
    for partition, count in PARTITIONS.items():
        cases = list(dataset.examples(pointer, "C", FEEDBACK_VARIANT, partition))
        if len(cases) != count:
            raise ValueError(f"Tahoe C {partition} has the wrong group coverage")
        for request, target in cases:
            if request.background["plate"] != target.independent_unit_id or request.example_id != target.example_id:
                raise ValueError("Tahoe C endpoint request does not match its measured group")
            members.append(SplitMember(request.example_id, partition, {"plate": target.independent_unit_id}))
    validate_splits(members, ("plate",))


def publish(payload):
    pilot, destination = payload / "pilot-runs/O09", payload / "runs/O09"
    reference = pilot / "c-fixed-reveal-plates-v1"
    proof = read_document(reference / "verification.json")
    manifest = payload / "data/manifests/O09.json"
    membership = manifest.with_name("O09.frozen-plate-membership.json")
    frozen_hash = file_sha256(membership)
    plates = set(read_document(membership)["folds"])
    if (proof["status"] != "h100_plate_feedback_replays_verified" or
            proof["frozen_membership_sha256"] != frozen_hash or set(proof["folds"]) != plates):
        raise ValueError("Tahoe C reference differs from the audited plate membership")
    checked = {method: checked_run(pilot / name, method, status, frozen_hash, plates)
               for method, (name, status) in RUNS.items()}
    state = pilot / RUNS["B13"][0]
    destination.mkdir(parents=True, exist_ok=True)
    for method, summary in checked.items():
        name, _ = RUNS[method]
        candidate = pilot / name
        for lane, suffix in (("primary", ""), ("replay", "-replay")):
            with TemporaryDirectory(prefix=".tahoe-c-formal-", dir=pilot) as temporary:
                stage = Path(temporary) / name
                stage.mkdir()
                scores = {}
                for plate, auc in summary["folds"].items():
                    number = int(plate.removeprefix("plate"))
                    reference_fold = reference / "folds" / plate / "inputs"
                    vehicle = state / "folds" / plate / "fit-vehicles.npz"
                    pointer = stage / f"fold-{number}.json"
                    write_json(pointer, {"task": "C", "fold": number, "plate": plate, "acquisition_manifest": str(manifest),
                               "reference_fold_inputs": str(reference_fold),
                               "reference_fold_sha256": proof["folds"][plate]["frozen_run_spec_sha256"],
                               "fit_vehicle_matrix": str(vehicle), "fit_vehicle_sha256": file_sha256(vehicle)})
                    check_interface(pointer)
                    copyfile(candidate / lane / f"{plate}.metrics.json", stage / f"{method}.fold-{number}.metrics.json")
                    copyfile(candidate / lane / f"{plate}.pt", stage / f"{method}.fold-{number}.pt")
                    scores[str(number)] = {method: auc["cumulative_residual"]}
                for file in ("fit-spec.json", "runtime-lock.json"):
                    copyfile(candidate / lane / file, stage / file)
                write_json(stage / "run-spec.json", {"source": "O09", "task": "C", "variant": FEEDBACK_VARIANT,
                           "track": "controlled", "source_version": VERSION, "conversion": FEEDBACK_CONVERSION,
                           "method": method, "policy": "cumulative_residual", "candidate_run": name,
                           "frozen_membership_sha256": frozen_hash,
                           "reference_sha256": file_sha256(reference / "verification.json"),
                           "replay_receipt_sha256": file_sha256(candidate / "verification.json")})
                write_json(stage / "summary.json", {"source": "O09", "task": "C", "variant": FEEDBACK_VARIANT,
                           "method": method, "folds": scores})
                output = destination / (name + suffix)
                if not output.exists():
                    stage.rename(output)
                elif ({path.name for path in stage.iterdir()} != {path.name for path in output.iterdir()} or
                        any(file_sha256(p) != file_sha256(output / p.name) for p in stage.iterdir())):
                    raise ValueError(f"Saved formal Tahoe C results differ at {output}")
        print(f"Indexed Tahoe C {method} on {len(plates)} independently replayed H100 plates", flush=True)
    write_json(destination / "c-acceptance.json", {"source": "O09", "task": "C", "variant": FEEDBACK_VARIANT,
               "source_version": VERSION, "origin": ORIGIN, "scope": "fixed-order feedback on a representative dose",
               "frozen_membership_sha256": frozen_hash, "query_plates": len(plates),
               "query_groups": proof["query_groups"], "retention_groups": proof["retention_groups"],
               "h100_independent_replay": list(RUNS)}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    with (payload / "pilot-runs/O09/.formal-c-publish.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(payload)


if __name__ == "__main__":
    main()
