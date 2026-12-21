"""Validate Tahoe's learning replay interface and publish the selector evidence."""

import argparse
import fcntl
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch

from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.interfaces import SplitMember, validate_splits
from biowm.o02_benchmark import file_sha256
from biowm.o09_adapter import ORIGIN, VERSION
from biowm.o09_d_endpoint import CONVERSION, FEEDBACK_PARTITIONS
from biowm.o09_d_models import METHOD_VARIANT, MODELS
from biowm.o09_learning_replay import BUDGETS, ORDERS, VARIANT, score_order
from biowm.prefix_models import runtime_lock
from biowm.registry import Registry
from biowm.replay import OfflineReplay


def verified_scores(root, variant, status, plates, membership_hash, plan_hash):
    proof = read_document(root / "verification.json")
    spec = root / "run-spec.json"
    first, replay = root / "primary", root / "replay"
    for name in ("runtime-lock.json", "scores.json"):
        if (first / name).read_bytes() != (replay / name).read_bytes():
            raise ValueError(f"Tahoe D replay differs in {root.name}/{name}")
    runtime, report = (read_document(first / name) for name in ("runtime-lock.json", "scores.json"))
    if ((proof["source"], proof["task"], proof["mode"], proof["variant"], proof["status"])
            != ("O09", "D", "learning", variant, status)
            or tuple(proof["budgets"]) != BUDGETS or proof["frozen_membership_sha256"] != membership_hash
            or proof.get("selection_plan_sha256", proof["run_spec_sha256"]) != plan_hash
            or report["run_spec_sha256"] != proof["run_spec_sha256"] or file_sha256(spec) != proof["run_spec_sha256"]
            or set(report["folds"]) != plates or set(proof["folds"]) != plates
            or runtime["device"] != "cuda" or "H100" not in runtime["cuda"]["device_name"]):
        raise ValueError(f"Unverified Tahoe D scores in {root}")
    for plate, scores in report["folds"].items():
        metrics = f"{plate}.metrics.json"
        if set(scores) != set(ORDERS):
            raise ValueError(f"Tahoe D saved selection orders differ in {root.name}/{plate}")
        if variant == METHOD_VARIANT and any(read_document(lane / metrics) != scores for lane in (first, replay)):
            raise ValueError(f"Tahoe D saved score differs in {root.name}/{plate}")
        compact = {name: {**row, "points": [{key: value for key, value in point.items() if key != "group_energy"}
                                           for point in row["points"]]} for name, row in scores.items()}
        if compact != proof["folds"][plate]:
            raise ValueError(f"Tahoe D score differs from the independent replay receipt in {root.name}/{plate}")
    return report["folds"]


def checked_interface(dataset, pointer, device):
    card = dataset.task_card(pointer, "D", VARIANT)
    spec, plan = dataset.learning_fold(pointer)
    plate = spec["query_plate"]
    if (dataset.data_card(pointer).allowed_tasks != ("D",) or card.primary_metric != "independent_query_gain"
            or card.metric_options["budgets"] != BUDGETS):
        raise ValueError("Tahoe D data card differs from the accepted replay")
    cases, members = {}, []
    for partition in ("test", *FEEDBACK_PARTITIONS):
        cases[partition] = dict()
        for request, target in dataset.examples(pointer, "D", VARIANT, partition):
            group = int(request.example_id.rsplit("/", 1)[1]) - 1
            if (request.background["plate"] != target.independent_unit_id or request.example_id != target.example_id
                    or request.target_features != target.feature_names or group in cases[partition]):
                raise ValueError(f"Tahoe D request does not match its measured group on {plate}")
            cases[partition][group] = (request, target)
            members.append(SplitMember(request.example_id, partition, {"plate": target.independent_unit_id}))
        if list(cases[partition]) != plan["groups"]:
            raise ValueError(f"Tahoe D {partition} has the wrong group coverage on {plate}")
    validate_splits(members, ("plate",))
    outcomes = {target.example_id: (request, target) for role in FEEDBACK_PARTITIONS
                for request, target in cases[role].values()}
    candidates = dataset.candidates(pointer)
    for candidate in candidates:
        request, target = outcomes[candidate.id]
        group = int(request.example_id.rsplit("/", 1)[1]) - 1
        if candidate.independent_unit_id != target.independent_unit_id or candidate.metadata != {"group": group}:
            raise ValueError(f"Tahoe D public metadata differs from the audited candidate on {plate}")

    def tensors(case):
        request, target = case
        return tuple(torch.as_tensor(values, dtype=torch.float64, device=device)
                     for values in (target.value[0], request.observations[0].values))

    heldout = {group: tensors(case) for group, case in cases["test"].items()}
    recomputed, coverage = {}, {}
    for name in ORDERS:
        schedule = plan["schedules"][name]
        order = [cases[f"feedback_{reveal}"][group][0].example_id for group, reveal in schedule]
        replay = OfflineReplay(candidates, outcomes, BUDGETS[-1], batch_limit=1, feedback_order=order,
                               withheld_units=(plate, spec["retention_plate"]), public_fields=("group",))

        def reveal(group, number):
            request, _ = cases[f"feedback_{number}"][group]
            available, = replay.available()
            if available.id != request.example_id or set(available.metadata) != {"group"}:
                raise ValueError(f"Tahoe D disclosure is outside the frozen order on {plate}")
            event = replay.reveal((available.id,))
            if event.cost != 1 or event.total_spent != len(replay.history):
                raise ValueError(f"Tahoe D disclosure cost mismatch on {plate}")
            outcome, = event.outcomes
            return tensors(outcome)

        replay_score = score_order(schedule, plan["groups"], reveal, heldout)
        if replay.remaining != 0 or len(replay.history) != BUDGETS[-1]:
            raise ValueError(f"Tahoe D disclosure budget mismatch on {plate}")
        recomputed[name] = replay_score
        coverage[name] = [len({group for group, _ in schedule[:budget]}) for budget in BUDGETS]
    return recomputed, coverage


def aggregate(scores, coverage):
    gains = {}
    for plate, orders in scores.items():
        if set(orders) != set(ORDERS):
            raise ValueError(f"Tahoe D order scores missing on {plate}")
        for name, row in orders.items():
            points = row["points"]
            if ([point["budget"] for point in points] != list(BUDGETS)
                    or [point["unique_revealed_groups"] for point in points] != coverage[plate][name]):
                raise ValueError(f"Tahoe D budget or group coverage differs on {plate} for {name}")
        random, covered = (orders[name]["points"] for name in ORDERS)
        if random[0]["group_energy"] != covered[0]["group_energy"]:
            raise ValueError(f"Tahoe D selector changes initial query predictions on {plate}")
        gains[plate] = random[-1]["query_energy"] - covered[-1]["query_energy"]
    return {"coverage_vs_random_terminal_gain": mean(gains.values()),
            "paired_sample_sd": stdev(gains.values()), "coverage_wins": sum(gain > 0 for gain in gains.values()),
            "fold_differences": gains}


def publish_model_runs(pilot, acceptance, sources, scores):
    output = acceptance.parent
    for method, (task_c_run, _) in MODELS.items():
        source = sources[method]
        recipe = read_document(source / "run-spec.json")
        if recipe["task_c_acceptance_sha256"] != file_sha256(output / "c-acceptance.json"):
            raise ValueError(f"Tahoe D {method} requires its frozen Task C model acceptance")
        spec = {**recipe, "variant": VARIANT, "scoring_variant": METHOD_VARIANT,
                "scoring_recipe_sha256": file_sha256(source / "run-spec.json"),
                "learning_acceptance_sha256": file_sha256(acceptance / "acceptance.json")}
        with TemporaryDirectory(prefix=".tahoe-d-model-formal-", dir=pilot) as temporary:
            staged = []
            for lane, suffix in (("replay", "-replay"), ("primary", "")):
                name = source.name + suffix
                stage = Path(temporary) / name
                stage.mkdir()
                summary = {}
                for plate, orders in sorted(scores[method].items()):
                    number = plate.removeprefix("plate")
                    identifier = f"fold-{number}"
                    weight = f"{method}.{identifier}.pt"
                    checkpoint = output / (task_c_run + suffix) / weight
                    if file_sha256(checkpoint) != recipe["checkpoints"][lane][plate]:
                        raise ValueError(f"Tahoe D {method} {lane} checkpoint differs from the replay recipe on {plate}")
                    copyfile(checkpoint, stage / weight)
                    copyfile(acceptance / f"{plate}.json", stage / f"{identifier}.json")
                    copyfile(source / lane / f"{plate}.metrics.json", stage / f"{method}.{identifier}.metrics.json")
                    summary[number] = {method: orders["coverage_first"]["independent_query_gain"]}
                copyfile(source / lane / "runtime-lock.json", stage / "runtime-lock.json")
                write_json(stage / "run-spec.json", spec)
                write_json(stage / "summary.json", {"source": "O09", "task": "D", "variant": VARIANT,
                           "methods": [method], "summary_metric": "independent_query_gain",
                           "summary_order": "coverage_first", "folds": summary})
                destination = output / name
                if destination.exists() and (
                        {path.name for path in stage.iterdir()} != {path.name for path in destination.iterdir()}
                        or any(file_sha256(path) != file_sha256(destination / path.name) for path in stage.iterdir())):
                    raise ValueError(f"Saved formal Tahoe D data differs at {destination}")
                staged.append((stage, destination))
            for stage, destination in staged:
                if not destination.exists():
                    stage.rename(destination)
        print(f"Indexed Tahoe D {method} on {len(summary)} independently replayed H100 plates", flush=True)


def publish(payload, destination):
    manifest = payload / "data/manifests/O09.json"
    membership = manifest.with_name("O09.frozen-plate-membership.json")
    membership_hash = file_sha256(membership)
    plates = set(read_document(membership)["folds"])
    pilot = payload / "pilot-runs/O09"
    baseline = pilot / "d-fixed-measured-learning-v1"
    feedback = pilot / "c-fixed-reveal-plates-v1"
    plan_file = baseline / "run-spec.json"
    plan_hash = file_sha256(plan_file)
    plan = read_document(plan_file)
    feedback_receipt = feedback / "verification.json"
    if (set(plan["folds"]) != plates or plan["feedback_receipt_sha256"] != file_sha256(feedback_receipt)
            or plan["frozen_membership_sha256"] != membership_hash):
        raise ValueError("Tahoe D and C use different frozen inputs")
    root_by_predictor = {"matched_vehicle": baseline}
    scores = {"matched_vehicle": verified_scores(
        baseline, VARIANT, "h100_learning_replays_verified", plates, membership_hash, plan_hash,
    )}
    for method in MODELS:
        root = pilot / f"d-model-learning-{method.lower()}-v1"
        root_by_predictor[method] = root
        scores[method] = verified_scores(
            root, METHOD_VARIANT, "h100_model_learning_replays_verified", plates, membership_hash, plan_hash,
        )
        if read_document(root / "run-spec.json")["method"] != method:
            raise ValueError(f"Tahoe D run uses a different checkpoint method for {method}")

    registry = Registry.load()
    registry.validate()
    dataset = registry.dataset_adapter("O09")
    device, runtime = runtime_lock("B03", "cuda")
    if "H100" not in runtime["cuda"]["device_name"]:
        raise ValueError("Tahoe D formal replay requires H100")
    coverage, queries = {}, 0
    with TemporaryDirectory(prefix=".tahoe-d-formal-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        for plate, fixed in sorted(plan["folds"].items()):
            pointer = stage / f"{plate}.json"
            vehicle = pilot / "c13-state-fixed-reveal-v1" / "folds" / plate / "fit-vehicles.npz"
            write_json(pointer, {"task": "D", "plate": plate, "acquisition_manifest": str(manifest),
                       "reference_fold_inputs": str(feedback / "folds" / plate / "inputs"),
                       "reference_fold_sha256": fixed["input_spec_sha256"],
                       "fit_vehicle_matrix": str(vehicle), "fit_vehicle_sha256": file_sha256(vehicle),
                       "selection_plan": str(plan_file), "selection_plan_sha256": plan_hash})
            recomputed, coverage[plate] = checked_interface(dataset, pointer, device)
            if json.loads(json.dumps(recomputed)) != scores["matched_vehicle"][plate]:
                raise ValueError(f"Tahoe D formal H100 replay differs from the saved score on {plate}")
            queries += len(fixed["groups"])
            print(f"Verified Tahoe D pool, budget and H100 scores on {plate}", flush=True)
        report = {"source": "O09", "task": "D", "mode": "learning", "variant": VARIANT,
                  "status": "accepted_independent_h100_replay", "conversion": CONVERSION,
                  "source_version": VERSION, "origin": ORIGIN, "runtime": runtime["cuda"]["device_name"],
                  "query_plates": len(plates), "query_groups": queries, "measured_candidates": 2 * queries,
                  "frozen_membership_sha256": membership_hash, "selection_plan_sha256": plan_hash,
                  "budgets": BUDGETS, "unit_cost": 1, "orders": ORDERS,
                  "verification_sha256": {name: file_sha256(root / "verification.json")
                                          for name, root in root_by_predictor.items()},
                  "selector_differences": {name: aggregate(rows, coverage) for name, rows in scores.items()}}
        write_json(stage / "acceptance.json", report)
        if destination.exists():
            if ({p.name for p in destination.iterdir()} != {p.name for p in stage.iterdir()}
                    or any(file_sha256(path) != file_sha256(destination / path.name) for path in stage.iterdir())):
                raise ValueError("Saved Tahoe D formal evidence differs from this audit")
        else:
            stage.rename(destination)
    publish_model_runs(pilot, destination, root_by_predictor, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    payload = parser.parse_args().payload.resolve()
    destination = payload / "runs/O09/d-learning-accepted-v1"
    with (destination.parent / ".formal-d-publish.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(payload, destination)


if __name__ == "__main__":
    main()
