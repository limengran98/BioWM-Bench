"""Bind the independently replayed Tahoe B models to formal endpoint evidence."""

import argparse
import fcntl
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document
from biowm.interfaces import SplitMember, validate_splits
from biowm.o02_benchmark import file_sha256
from biowm.o09_adapter import CONVERSION, ORIGIN, VARIANT, VERSION, TahoePlateB
from biowm.o09_b_reference import ALL_ELIGIBLE_VARIANT


RUNS = {"B11": "b11-cpa-known-plate-v1", "B13": "b13-state-known-plate-v1"}
VERIFIED = {"B11": "h100_cpa_replays_verified", "B13": "h100_state_replays_verified"}
EXPANDED_RUNS = {"B11": "b11-cpa-all-eligible-plate-v1", "B13": "b13-state-all-eligible-plate-v1"}


def check_endpoint(adapter, pointer, group_count, query_groups):
    card = adapter.task_card(pointer, "B", ALL_ELIGIBLE_VARIANT)
    if (card.metric_options["support_budgets"] != (0, 1) or
            adapter.data_card(pointer).counts.task_instances != query_groups):
        raise ValueError("Tahoe expanded B interface differs from the frozen budgets or coverage")
    members = []
    for partition in ("train", "support", "test"):
        examples = list(adapter.examples(pointer, "B", ALL_ELIGIBLE_VARIANT, partition))
        if len(examples) != group_count:
            raise ValueError(f"Tahoe expanded B has the wrong group coverage in {partition}")
        for request, target in examples:
            if request.background["plate"] != target.independent_unit_id or request.example_id != target.example_id:
                raise ValueError("Tahoe expanded B request differs from its measured group")
            members.append(SplitMember(request.example_id, partition, {"plate": target.independent_unit_id}))
    validate_splits(members, ("plate",))


def publish(payload, *, all_eligible=False):
    pilot, output = payload / "pilot-runs/O09", payload / "runs/O09"
    manifest = payload / "data/manifests/O09.json"
    parent = pilot / "b-known-condition-plate-folds-v1"
    reference = pilot / "b-known-condition-plate-all-eligible-v1" if all_eligible else parent
    runs = EXPANDED_RUNS if all_eligible else RUNS
    variant = ALL_ELIGIBLE_VARIANT if all_eligible else VARIANT
    scope = "all eligible groups under the frozen known-condition plate assignments" if all_eligible else "representative known-dose plate holdout"
    state = pilot / runs["B13"]
    audited_path = manifest.with_name("O09.frozen-plate-membership.json")
    audited = read_document(audited_path)
    proof_path = reference / "verification.json"
    proof = read_document(proof_path)
    if (proof["status"] != "h100_plate_replays_verified" or proof["variant"] != variant or
            proof["frozen_membership_sha256"] != file_sha256(audited_path) or set(proof["folds"]) != set(audited["folds"])):
        raise ValueError("Tahoe B baseline does not bind all audited query plates")
    receipts = {method: read_document(pilot / name / "verification.json") for method, name in runs.items()}
    if all_eligible:
        from biowm.o09_b_all_eligible import VARIANT as MODEL_VARIANT, verify

        for method, name in runs.items():
            receipt = receipts[method]
            if ((receipt["status"], receipt["source"], receipt["task"], receipt["variant"], receipt["method"], receipt["query_groups"]) !=
                    ("h100_replays_verified", "O09", "B", MODEL_VARIANT, method, proof["query_groups"])):
                raise ValueError(f"Expected the all-eligible Tahoe B H100 receipt for {method}")
            verify(reference, parent, audited_path, pilot / name, method, state)
    output.mkdir(parents=True, exist_ok=True)
    adapter = TahoePlateB()
    for method, name in runs.items():
        run = pilot / name
        first, replay = run / "primary", run / "replay"
        summary = read_document(first / "summary.json")
        verified = receipts[method]
        lock = read_document(first / "runtime-lock.json")
        status = "h100_replays_verified" if all_eligible else VERIFIED[method]
        if (set(summary["folds"]) != set(proof["folds"]) or summary["method"] != method or
                verified["status"] != status or verified["method"] != method or set(verified["folds"]) != set(proof["folds"]) or
                summary["input_spec_sha256"] != file_sha256(run / "input-spec.json") or
                lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"]):
            raise ValueError(f"Expected the full frozen Tahoe B H100 receipt for {method}")
        for filename in ("summary.json", "fit-spec.json", "runtime-lock.json"):
            if (first / filename).read_bytes() != (replay / filename).read_bytes():
                raise ValueError(f"Tahoe B replay differs in {method} {filename}")
        for plate, auc in summary["folds"].items():
            metric, weight = f"{plate}.metrics.json", f"{plate}.pt"
            if (auc != verified["folds"][plate][method] or (first / metric).read_bytes() != (replay / metric).read_bytes() or
                    not equal_checkpoint(first / weight, replay / weight)):
                raise ValueError(f"Tahoe B replay differs in {method} {plate}")
        for phase, destination in ((first, output / name), (replay, output / (name + "-replay"))):
            with TemporaryDirectory(prefix=".tahoe-formal-", dir=pilot) as directory:
                stage = Path(directory) / name
                stage.mkdir()
                grouped = {}
                for plate, auc in summary["folds"].items():
                    number = int(plate.removeprefix("plate"))
                    inputs = reference / "folds" / plate / "inputs"
                    vehicle = state / "folds" / plate / "fit-vehicles.npz"
                    pointer = stage / f"fold-{number}.json"
                    fold = {"fold": number, "plate": plate, "acquisition_manifest": str(manifest),
                            "reference_fold_inputs": str(inputs), "reference_fold_sha256": proof["folds"][plate]["frozen_run_spec_sha256"],
                            "fit_vehicle_matrix": str(vehicle), "fit_vehicle_sha256": file_sha256(vehicle)}
                    if all_eligible:
                        fold.update(variant=variant)
                    write_json(pointer, fold)
                    if all_eligible:
                        check_endpoint(adapter, pointer, proof["folds"][plate]["groups"], proof["query_groups"])
                    else:
                        adapter.task_card(pointer, "B", variant)
                    copyfile(phase / f"{plate}.metrics.json", stage / f"{method}.fold-{number}.metrics.json")
                    copyfile(phase / f"{plate}.pt", stage / f"{method}.fold-{number}.pt")
                    grouped[str(number)] = {method: auc}
                for filename in ("fit-spec.json", "runtime-lock.json"):
                    copyfile(phase / filename, stage / filename)
                protocol = {"source": "O09", "task": "B", "variant": variant, "track": "controlled", "scope": scope,
                            "source_version": VERSION, "conversion": CONVERSION, "reference_sha256": file_sha256(proof_path),
                            "frozen_membership_sha256": file_sha256(audited_path), "method": method,
                            "method_inputs_sha256": summary["input_spec_sha256"], "candidate_run": name}
                if all_eligible:
                    protocol.update(replay_receipt_sha256=file_sha256(run / "verification.json"))
                write_json(stage / "run-spec.json", protocol)
                write_json(stage / "summary.json", {"source": "O09", "task": "B", "variant": variant, "method": method, "folds": grouped})
                if not destination.exists():
                    stage.rename(destination)
                    continue
                if ({p.name for p in stage.iterdir()} != {p.name for p in destination.iterdir()} or
                        any(file_sha256(p) != file_sha256(destination / p.name) for p in stage.iterdir())):
                    raise ValueError(f"Existing Tahoe B evidence differs at {destination}")
        print(f"Indexed Tahoe B {method} on {len(grouped)} independently replayed H100 plates", flush=True)
    acceptance = {"source": "O09", "task": "B", "variant": variant, "source_version": VERSION, "origin": ORIGIN, "scope": scope,
                  "frozen_membership_sha256": file_sha256(audited_path), "query_plates": len(proof["folds"]),
                  "query_groups": proof["query_groups"], "h100_independent_replay": list(runs)}
    filename = "b-all-eligible-acceptance.json" if all_eligible else "b-acceptance.json"
    if all_eligible:
        acceptance.update(reference_sha256=file_sha256(proof_path), parent_variant=VARIANT,
                          parent_query_groups=sum(fold["parent_groups_reproduced"] for fold in proof["folds"].values()),
                          model_receipts_sha256={method: file_sha256(pilot / name / "verification.json") for method, name in runs.items()})
    write_json(output / filename, acceptance, freeze=all_eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--all-eligible", action="store_true", help="Publish the separately replayed all-eligible plate variant")
    args = parser.parse_args()
    payload = args.payload.resolve()
    with (payload / "pilot-runs/O09/.formal-b-publish.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(payload, all_eligible=args.all_eligible)


if __name__ == "__main__":
    main()
