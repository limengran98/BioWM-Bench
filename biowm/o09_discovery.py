"""Replay independently confirmed expression-separation events on frozen Tahoe plates."""

import argparse
from dataclasses import replace
import fcntl
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .bergen_benchmark import write_json
from .evidence import read_document
from .interfaces import Candidate, SplitMember, validate_splits
from .metrics import confirmed_hits
from .o02_benchmark import file_sha256
from .o03_b_h100 import energy
from .o09_adapter import FEEDBACK_VARIANT, VERSION
from .o09_c13 import checked_fold, checked_inputs
from .o09_d_endpoint import TahoePlateLearning
from .o09_learning_replay import read_matrix
from .prefix_models import runtime_lock
from .replay import OfflineReplay


VARIANT = "independent_plate_discovery_v1"
CONVERSION = "tahoe-plate-task-d-discovery-v1"
BUDGETS = (0, 8, 16, 32)
COST = 2
CELLS = 16
ORDERS = ("random", "fit_rank")
PARTITIONS = {"screen": "feedback_1", "confirm": "test"}
LANES = ("primary", "replay")
SOURCE_FILES = ("o09_discovery.py", "o09_adapter.py", "o09_d_endpoint.py", "o09_c13.py", "o03_b_h100.py", "replay.py")


def plate_paths(payload, plate):
    pilot = payload / "pilot-runs/O09"
    return (pilot / "c-fixed-reveal-plates-v1" / "folds" / plate / "inputs",
            pilot / "c13-state-fixed-reveal-v1" / "folds" / plate)


def query_groups(spec):
    return [i for i, group in enumerate(spec["groups"]) if group["cohort"] == "query"]


class TahoePlateDiscovery(TahoePlateLearning):
    def data_card(self, manifest):
        if read_document(manifest).get("mode") != "discovery":
            return super().data_card(manifest)
        self.discovery_fold(manifest)
        return replace(self.feedback_data_card(manifest), allowed_tasks=("D",), conversion_version=CONVERSION,
                       backgrounds_and_controls="Separate fit, screening and confirmation plates.")

    def discovery_fold(self, manifest):
        pointer = read_document(manifest)
        if (pointer["task"], pointer.get("mode")) != ("D", "discovery"):
            raise ValueError("Expected a Tahoe D discovery fold")
        plan_path = Path(pointer["selection_plan"])
        if file_sha256(plan_path) != pointer["selection_plan_sha256"]:
            raise ValueError("Tahoe discovery plan differs from the frozen hash")
        plan = read_document(plan_path)
        _, membership, spec, _, _ = self.load_fold(manifest, task="C", variant=FEEDBACK_VARIANT)
        plate = spec["query_plate"]
        fixed = plan["folds"][plate]
        groups = query_groups(spec)
        if ((plan["source"], plan["task"], plan["mode"], plan["variant"], tuple(plan["budgets"]),
             plan["cost_per_candidate"], plan["cells_per_arm"]) != ("O09", "D", "discovery", VARIANT, BUDGETS, COST, CELLS)
                or plan["frozen_membership_sha256"] != spec["frozen_membership_sha256"]
                or set(plan["folds"]) != set(membership["folds"]) or fixed["groups"] != groups
                or fixed["reference_fold_sha256"] != pointer["reference_fold_sha256"]
                or fixed["vehicle_sha256"] != pointer["fit_vehicle_sha256"]
                or len(groups) != BUDGETS[-1] // COST or set(fixed["orders"]) != set(ORDERS)
                or any(sorted(order) != groups for order in fixed["orders"].values())
                or not isfinite(fixed["vehicle_threshold"]) or fixed["vehicle_threshold"] < 0):
            raise ValueError(f"Tahoe D discovery fold contract differs on {plate}")
        return spec, fixed

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("D", VARIANT):
            return super().task_card(manifest, task, variant)
        _, fixed = self.discovery_fold(manifest)
        return replace(
            super().task_card(manifest, "C", FEEDBACK_VARIANT), task=task, variant=variant, version=CONVERSION,
            primary_metric="confirmed_hits", metric_options={"point_metric": "energy_distance", "budgets": BUDGETS,
                      "vehicle_threshold": fixed["vehicle_threshold"], "cells_per_arm": CELLS, "aggregation": "plate"},
            feedback_or_selection={"mode": "discovery", "screen": "screen", "confirmation": "confirm",
                                   "budget_unit": "one measured group on one plate", "candidate_cost": COST},
        )

    def examples(self, manifest, task, variant, partition):
        if (task, variant) != ("D", VARIANT):
            yield from super().examples(manifest, task, variant, partition)
            return
        self.task_card(manifest, task, variant)
        for request, target in super().examples(manifest, "C", FEEDBACK_VARIANT, PARTITIONS[partition]):
            observation, = request.observations
            values, = target.value
            yield replace(request, observations=(replace(observation, values=observation.values[:CELLS]),)), replace(
                target, value=(values[:CELLS],))

    def candidates(self, manifest):
        if read_document(manifest).get("mode") != "discovery":
            return super().candidates(manifest)
        spec, fixed = self.discovery_fold(manifest)
        return tuple(Candidate(f"O09/{spec['query_plate']}/feedback_1/{group+1}", spec["feedback_plates"][0],
                               COST, {"group": group}) for group in fixed["groups"])


def adapter():
    return TahoePlateDiscovery()


def freeze(payload, root, device):
    pilot = payload / "pilot-runs/O09"
    reference, state = (pilot / name for name in ("c-fixed-reveal-plates-v1", "c13-state-fixed-reveal-v1"))
    membership = payload / "data/manifests/O09.frozen-plate-membership.json"
    contract, proof, frozen = checked_inputs(reference, state, membership)
    folds = {}
    for plate in proof["folds"]:
        spec, arrays, vehicles = checked_fold(reference, state, plate, contract, proof, frozen)
        groups = query_groups(spec)
        controls = read_document(vehicles.with_suffix(".json"))["samples"]
        shape = spec["cells_per_treatment"], len(spec["genes"])
        distance, noise = {}, {}
        with np.load(arrays, allow_pickle=False) as fitted, np.load(vehicles, allow_pickle=False) as reference_arrays:
            fit_vehicle = read_matrix(reference_arrays, "vehicle", (len(spec["groups"]), *shape), device)
            for group in groups:
                (first, line1), (second, line2) = controls[group]
                if first == second or line1 != line2 or shape[0] != 2 * CELLS:
                    raise ValueError(f"Expected two matched fit vehicle wells at equal sizes on {plate}")
                fit = read_matrix(fitted, f"{group}_fit", shape, device)[:CELLS]
                a, b = fit_vehicle[group].split(CELLS)
                noise[group] = energy(a, b)
                distance[group] = mean((energy(fit, a), energy(fit, b)))
        random = groups.copy()
        seed = int.from_bytes(sha256(f"{VARIANT}/{plate}".encode()).digest(), "big")
        Random(seed).shuffle(random)
        folds[plate] = {"groups": groups, "orders": {"random": random,
                        "fit_rank": sorted(random, key=distance.__getitem__, reverse=True)},
                        "vehicle_threshold": max(noise.values()), "fit_noise": noise, "fit_prior": distance,
                        "reference_fold_sha256": proof["folds"][plate]["frozen_run_spec_sha256"],
                        "vehicle_sha256": file_sha256(vehicles)}
    recipe = {"source": "O09", "task": "D", "mode": "discovery", "variant": VARIANT,
              "source_version": VERSION, "budgets": BUDGETS, "cost_per_candidate": COST, "cells_per_arm": CELLS,
              "frozen_membership_sha256": file_sha256(membership),
              "reference_receipt_sha256": file_sha256(reference / "verification.json"),
              "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in SOURCE_FILES},
              "hit_rule": "Both measured plate distances exceed the maximum fit-only matched vehicle-well distance.",
              "cost_rule": "One unit for each measured screening or confirmation group.",
              "folds": folds}
    write_json(root / "run-spec.json", recipe, freeze=True)


def descriptor(payload, plan, plate, fixed):
    reference, fit = plate_paths(payload, plate)
    return {"task": "D", "mode": "discovery", "plate": plate,
            "acquisition_manifest": str(payload / "data/manifests/O09.json"),
            "reference_fold_inputs": str(reference), "reference_fold_sha256": fixed["reference_fold_sha256"],
            "fit_vehicle_matrix": str(fit / "fit-vehicles.npz"), "fit_vehicle_sha256": fixed["vehicle_sha256"],
            "selection_plan": str(plan), "selection_plan_sha256": file_sha256(plan)}


def checked_plan(payload, path):
    spec = read_document(path)
    membership = payload / "data/manifests/O09.frozen-plate-membership.json"
    reference = payload / "pilot-runs/O09/c-fixed-reveal-plates-v1/verification.json"
    if (spec["frozen_membership_sha256"] != file_sha256(membership)
            or spec["reference_receipt_sha256"] != file_sha256(reference)
            or set(spec["folds"]) != set(read_document(membership)["folds"])
            or spec["code_sha256"] != {name: file_sha256(Path(__file__).with_name(name)) for name in SOURCE_FILES}):
        raise ValueError("Tahoe discovery source or code differs from the frozen plan")
    return spec


def run_order(candidates, outcomes, order, confirmation_plate):
    ids = {candidate.metadata["group"]: candidate.id for candidate in candidates}
    replay = OfflineReplay(candidates, outcomes, BUDGETS[-1], batch_limit=1,
                           feedback_order=[ids[group] for group in order], public_fields=("group",),
                           withheld_units=(confirmation_plate,))
    oracle = max((row["utility"] for row in outcomes.values() if row["confirmed"]), default=None)
    revealed, trace, points, first_hit = [], [], [], None
    for budget in BUDGETS:
        while len(revealed) * COST < budget:
            available, = replay.available()
            event = replay.reveal((available.id,))
            outcome, = event.outcomes
            revealed.append(outcome)
            trace.append(available.metadata["group"])
            if event.total_spent != len(revealed) * COST or event.cost != COST:
                raise ValueError("Tahoe discovery must charge for both measured plates")
            if outcome["confirmed"] and first_hit is None:
                first_hit = len(revealed) * COST
        best = max((row["utility"] for row in revealed if row["confirmed"]), default=None)
        points.append({"budget": budget, "queried_candidates": len(revealed),
                       "confirmed_hits": confirmed_hits(row["confirmed"] for row in revealed),
                       "best_confirmed_utility": best, "simple_regret": None if best is None else oracle - best})
    if replay.remaining or len(trace) != len(candidates):
        raise ValueError("Tahoe discovery did not exhaust the fixed pool once")
    return {"points": points, "budget_to_first_hit": first_hit, "reveal_order": trace}


def score_fold(dataset, pointer, device):
    spec, plan = dataset.discovery_fold(pointer)
    card = dataset.task_card(pointer, "D", VARIANT)
    roles, members = {}, []
    for role in PARTITIONS:
        scores = {}
        for request, target in dataset.examples(pointer, "D", VARIANT, role):
            group = int(request.example_id.rsplit("/", 1)[1]) - 1
            if group in scores or request.example_id != target.example_id:
                raise ValueError(f"Tahoe discovery identity collision on {pointer}")
            members.append(SplitMember(request.example_id, role, {"plate": target.independent_unit_id}))
            treated, vehicle = (torch.as_tensor(values, dtype=torch.float64, device=device)
                                for values in (target.value[0], request.observations[0].values))
            scores[group] = energy(treated, vehicle)
        if list(scores) != plan["groups"]:
            raise ValueError("Tahoe discovery measured groups must align across both plates")
        roles[role] = scores
    validate_splits(members, ("plate",))
    candidates = dataset.candidates(pointer)
    outcomes = {}
    for item in candidates:
        group = item.metadata["group"]
        screen, confirm = (roles[role][group] for role in PARTITIONS)
        utility = min(screen, confirm)
        outcomes[item.id] = {"screen": screen, "confirm": confirm, "utility": utility,
                             "confirmed": utility > card.metric_options["vehicle_threshold"]}
    return {"vehicle_threshold": plan["vehicle_threshold"],
            "available_confirmed_hits": confirmed_hits(row["confirmed"] for row in outcomes.values()),
            "outcomes": {item.metadata["group"]: outcomes[item.id] for item in candidates},
            "orders": {name: run_order(candidates, outcomes, plan["orders"][name], spec["query_plate"])
                       for name in ORDERS}}


def run(payload, root, device, runtime, lane):
    plan = root / "run-spec.json"
    spec = checked_plan(payload, plan)
    destination = root / lane
    destination.mkdir(exist_ok=True)
    write_json(destination / "runtime-lock.json", runtime, freeze=True)
    dataset = adapter()
    with TemporaryDirectory(prefix=".discovery-folds-", dir=root) as temporary:
        for plate, fixed in spec["folds"].items():
            pointer = Path(temporary) / f"{plate}.json"
            write_json(pointer, descriptor(payload, plan, plate, fixed))
            output = destination / f"{plate}.metrics.json"
            if not output.is_file():
                write_json(output, score_fold(dataset, pointer, device), freeze=True)
            print(f"Tahoe discovery {lane} {plate} on {runtime['cuda']['device_name']}", flush=True)


def verify(payload, root):
    plan = root / "run-spec.json"
    spec = checked_plan(payload, plan)
    first, replay = (root / lane for lane in LANES)
    names = ("runtime-lock.json", *(f"{plate}.metrics.json" for plate in spec["folds"]))
    if any((first / name).read_bytes() != (replay / name).read_bytes() for name in names):
        raise ValueError("Tahoe D discovery independently replayed scores differ")
    lock = read_document(first / "runtime-lock.json")
    if lock["device"] != "cuda" or "H100" not in lock["cuda"]["device_name"]:
        raise ValueError("Tahoe discovery requires independently replayed H100 scores")
    rows = {plate: read_document(first / f"{plate}.metrics.json") for plate in spec["folds"]}
    for plate, row in rows.items():
        fixed = spec["folds"][plate]
        for mode in ORDERS:
            policy = row["orders"][mode]
            points = policy["points"]
            if (policy["reveal_order"] != fixed["orders"][mode]
                    or [point["budget"] for point in points] != list(BUDGETS)
                    or points[-1]["confirmed_hits"] != row["available_confirmed_hits"]):
                raise ValueError(f"Tahoe discovery scope or budgets differ on {plate}/{mode}")
    curves = {}
    for i, budget in enumerate(BUDGETS):
        values = {mode: [row["orders"][mode]["points"][i]["confirmed_hits"] for row in rows.values()] for mode in ORDERS}
        differences = [a-b for a, b in zip(values["fit_rank"], values["random"], strict=True)]
        curves[budget] = {**{mode: mean(x) for mode, x in values.items()}, "paired_fit_rank_delta": mean(differences),
                          "paired_sample_sd": stdev(differences), "fit_rank_wins": sum(x > 0 for x in differences)}
    proof = {"source": "O09", "task": "D", "mode": "discovery", "variant": VARIANT, "source_version": VERSION,
             "status": "accepted_independent_h100_replay", "runtime": lock["cuda"]["device_name"],
             "frozen_membership_sha256": spec["frozen_membership_sha256"], "run_spec_sha256": file_sha256(plan),
             "query_plates": len(rows), "candidate_groups": sum(len(row["outcomes"]) for row in rows.values()),
             "budgets": BUDGETS, "cost_per_candidate": COST, "hit_rule": spec["hit_rule"], "curves": curves,
             "folds": {plate: {"available_confirmed_hits": row["available_confirmed_hits"],
                      "vehicle_threshold": row["vehicle_threshold"], "orders": {key: {
                          k: item for k, item in result.items() if k != "reveal_order"}
                          for key, result in row["orders"].items()}} for plate, row in rows.items()}}
    destination = payload / "runs/O09/d-discovery-accepted-v1"
    destination.mkdir(exist_ok=True)
    dataset = adapter()
    for plate, fixed in spec["folds"].items():
        path = destination / f"{plate}.json"
        write_json(path, descriptor(payload, plan, plate, fixed), freeze=True)
        card = dataset.task_card(path, "D", VARIANT)
        if card.primary_metric != "confirmed_hits" or dataset.data_card(path).allowed_tasks != ("D",):
            raise ValueError("Tahoe D discovery public cards differ from the verified scope")
    write_json(destination / "acceptance.json", proof, freeze=True)
    print(f"Verified Tahoe D discovery on {len(rows)} independent H100 plate folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("freeze", *LANES, "verify"))
    args = parser.parse_args()
    payload = args.payload.resolve()
    root = payload / "pilot-runs/O09/d-discovery-v1"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".phase.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            verify(payload, root)
        else:
            device, runtime = runtime_lock("B03", "cuda")
            if args.phase == "freeze":
                freeze(payload, root, device)
            else:
                run(payload, root, device, runtime, args.phase)


if __name__ == "__main__":
    main()
