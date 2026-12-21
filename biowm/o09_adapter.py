"""Frozen endpoint interfaces for the Tahoe representative plate protocols."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .evidence import read_document
from .interfaces import (Action, ContextValue, DataCard, ObservationBlock, ObservedTarget, SourceCounts,
                         SourceFile, TaskCard, build_prediction_request)
from .o02_benchmark import file_sha256
from .o09_b_reference import ALL_ELIGIBLE_VARIANT
from .o09_feedback import BUDGETS as FEEDBACK_BUDGETS, VARIANT as FEEDBACK_VARIANT, check_partition


REVISION = "349e2a55f5538a3e73b32a06c6bdd8e9e87011e8"
VERSION = f"Tahoe-100M-{REVISION}"
VARIANT = "known_condition_plate_pilot_v1"
CONVERSION = "tahoe-plate-task-b-v1"
FEEDBACK_CONVERSION = "tahoe-plate-task-c-v1"
ORIGIN = "huggingface:tahoebio/Tahoe-100M"


class TahoePlateB:
    @staticmethod
    @lru_cache(maxsize=16)
    def load_fold(manifest, *, task="B", variant=VARIANT):
        pointer = read_document(manifest)
        acquisition_path = Path(pointer["acquisition_manifest"])
        raw = read_document(acquisition_path)
        audit_path = acquisition_path.with_name("O09.frozen-plate-membership.json")
        frozen = read_document(audit_path)
        input_path = Path(pointer["reference_fold_inputs"])
        spec_path = input_path / "run-spec.json"
        spec = read_document(spec_path)
        plate = pointer["plate"]
        matrix, vehicle = input_path / "inputs.npz", Path(pointer["fit_vehicle_matrix"])
        if (raw["source_id"] != "O09" or raw["acquisition_status"] != "acquired" or
                raw["verified_files"] != frozen["acquired_files"] or raw["verified_bytes"] != frozen["acquired_bytes"] or
                frozen["source_revision"] != REVISION or frozen["status"] != "plate_membership_frozen" or
                spec["frozen_membership_sha256"] != file_sha256(audit_path) or
                (spec["source"], spec["task"], spec["variant"], spec["query_plate"]) != ("O09", task, variant, plate) or
                file_sha256(spec_path) != pointer["reference_fold_sha256"] or
                file_sha256(matrix) != spec["input_sha256"] or file_sha256(vehicle) != pointer["fit_vehicle_sha256"]):
            raise ValueError(f"Tahoe {task} inputs differ from the frozen acquisition and fold")
        training = set(frozen["folds"][plate]["train_plates"])
        if task == "B":
            reserved = {spec["support_plate"]}
        else:
            check_partition(spec)
            reserved = {spec["retention_plate"], *spec["feedback_plates"]}
            if tuple(spec["budgets"]) != FEEDBACK_BUDGETS:
                raise ValueError("Tahoe C feedback budgets differ from the frozen protocol")
        if not reserved <= training or any(group["fit_plate"] not in training - reserved for group in spec["groups"]):
            raise ValueError(f"Tahoe {task} fit and held-out role plates overlap")
        return raw, frozen, spec, matrix, vehicle

    def data_card(self, manifest):
        pointer = read_document(manifest)
        variant = pointer.get("variant", VARIANT)
        raw, frozen, spec, _, _ = self.load_fold(manifest, variant=variant)
        anchor, = (r for r in raw["files"] if r["file"] == "metadata/obs_metadata.parquet")
        files = (SourceFile(anchor["upstream_url"], Path(anchor["path"]), anchor["sha256"], "qualified expression cohort metadata"),)
        groups = 16 * len(frozen["folds"])
        if variant == ALL_ELIGIBLE_VARIANT:
            board_coverage = spec["coverage_by_query_plate"]
            if set(board_coverage) != set(frozen["folds"]):
                raise ValueError("Tahoe B all-eligible group counts must cover the frozen query plates")
            groups = sum(row["eligible_groups"] for row in board_coverage.values())
        counts = SourceCounts(samples=frozen["samples"], cells=frozen["expression_rows"], task_instances=groups)
        return DataCard("O09", ORIGIN, VERSION, CONVERSION, "CC0-1.0", files, counts, "Homo sapiens",
                        {"expression": "library-normalized log1p counts"}, "assay_stage", ("plate", "cell_line", "condition"),
                        "Unpaired endpoint populations with same-line vehicle controls.",
                        "Known condition and matched vehicle controls before scoring.", "One measured endpoint per group.",
                        "Held-out query plate and an independent support plate.", "Verified full-quality expression cohort.", ("B",), manifest)

    def task_card(self, manifest, task, variant):
        if task != "B" or variant not in (VARIANT, ALL_ELIGIBLE_VARIANT):
            raise KeyError((task, variant))
        _, _, spec, _, _ = self.load_fold(manifest, variant=variant)
        return TaskCard(task, variant, CONVERSION, "endpoint", "held_out_plate", "budget_auc",
                        {"point_metric": "energy_distance", "support_budgets": tuple(spec["budgets"]), "aggregation": "group/plate"},
                        ("vehicle_expression",), ("plate", "cell_line"), ("condition",), tuple(map(str, spec["genes"])),
                        "assay_stage", (1.0,), (), {}, {"budget_unit": "independent support plate"})

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        _, _, spec, matrix, fit_vehicle = self.load_fold(manifest, variant=variant)
        role = {"train": "fit", "support": "support", "test": "query"}.get(partition)
        if role is None:
            raise ValueError(f"Unknown Tahoe B partition {partition}")
        with np.load(matrix, allow_pickle=False) as arrays, np.load(fit_vehicle, allow_pickle=False) as fit:
            for i, group in enumerate(spec["groups"]):
                plate = group["fit_plate"] if role == "fit" else spec[f"{role}_plate"]
                controls = fit["vehicle"][i] if role == "fit" else arrays[f"{i}_{role}_controls"]
                measured = arrays[f"{i}_{role}"]
                if controls.shape != measured.shape or measured.shape != (32, len(card.target_features)):
                    raise ValueError("Tahoe endpoint arrays differ from the frozen group size")
                key = f"O09/{spec['query_plate']}/{role}/{i + 1}"
                context = {"plate": ContextValue(plate, 0.0), "cell_line": ContextValue(group["cell_line"], 0.0)}
                request = build_prediction_request(key, "endpoint", 0.0, (1.0,),
                    (ObservationBlock("vehicle_expression", 0.0, 0.0, controls, card.target_features),),
                    (Action("condition", 0.0, None, str(group["condition"]), 0.0, scheduled_at=0.0),), context,
                    observation_channels=card.observation_channels, action_channels=card.action_channels,
                    context_keys=card.context_keys, target_features=card.target_features)
                yield request, ObservedTarget(key, plate, "endpoint", (1.0,), card.target_features, (measured,))


class TahoePlateEndpoint(TahoePlateB):
    def data_card(self, manifest):
        if read_document(manifest).get("task") != "C":
            return super().data_card(manifest)
        return self.feedback_data_card(manifest)

    def feedback_data_card(self, manifest):
        raw, frozen, _, _, _ = self.load_fold(manifest, task="C", variant=FEEDBACK_VARIANT)
        anchor, = (row for row in raw["files"] if row["file"] == "metadata/obs_metadata.parquet")
        files = (SourceFile(anchor["upstream_url"], Path(anchor["path"]), anchor["sha256"],
                            "qualified expression cohort metadata"),)
        counts = SourceCounts(samples=frozen["samples"], cells=frozen["expression_rows"], task_instances=16 * len(frozen["folds"]))
        return DataCard("O09", ORIGIN, VERSION, FEEDBACK_CONVERSION, "CC0-1.0", files, counts, "Homo sapiens",
                        {"expression": "library-normalized log1p counts"}, "assay_stage", ("plate", "cell_line", "condition"),
                        "Unpaired treated and same-line vehicle populations.", "The condition and matched vehicle are visible.",
                        "One measured endpoint per group.", "Distinct fit, query, retention and two feedback plates.",
                        "Verified full-quality expression cohort.", ("C",), manifest)

    def task_card(self, manifest, task, variant):
        if task == "B":
            return super().task_card(manifest, task, variant)
        if (task, variant) != ("C", FEEDBACK_VARIANT):
            raise KeyError((task, variant))
        _, _, spec, _, _ = self.load_fold(manifest, task=task, variant=variant)
        return TaskCard(task, variant, FEEDBACK_CONVERSION, "endpoint", "held_out_plate", "budget_auc",
                        {"point_metric": "energy_distance", "feedback_budgets": FEEDBACK_BUDGETS, "aggregation": "group/plate"},
                        ("vehicle_expression",), ("plate", "cell_line"), ("condition",), tuple(map(str, spec["genes"])),
                        "assay_stage", (1.0,), (), {}, {"budget_unit": "one independent feedback plate",
                        "reveal_order": ("feedback_1", "feedback_2"), "query_partition": "test",
                        "retention_partition": "retention"})

    def examples(self, manifest, task, variant, partition):
        if task == "B":
            yield from super().examples(manifest, task, variant, partition)
            return
        card = self.task_card(manifest, task, variant)
        _, _, spec, matrix, fit_vehicle = self.load_fold(manifest, task=task, variant=variant)
        roles = {"train": "fit", "test": "query", "retention": "retention", "feedback_1": "feedback_1",
                 "feedback_2": "feedback_2"}
        if partition not in roles:
            raise ValueError(f"Unknown Tahoe C partition {partition}")
        role = roles[partition]
        plate_by_role = {"query": spec["query_plate"], "retention": spec["retention_plate"],
                         **{f"feedback_{i}": plate for i, plate in enumerate(spec["feedback_plates"], 1)}}
        with np.load(matrix, allow_pickle=False) as arrays, np.load(fit_vehicle, allow_pickle=False) as fit:
            for i, group in enumerate(spec["groups"]):
                if role != "fit" and role not in group["measured"]:
                    continue
                plate = group["fit_plate"] if role == "fit" else plate_by_role[role]
                controls = fit["vehicle"][i] if role == "fit" else arrays[f"{i}_{role}_controls"]
                measured = arrays[f"{i}_{role}"]
                shape = spec["cells_per_treatment"], len(card.target_features)
                if controls.shape != shape or measured.shape != shape:
                    raise ValueError(f"Tahoe C role {role} differs from the frozen group size")
                key = f"O09/{spec['query_plate']}/{role}/{i + 1}"
                context = {"plate": ContextValue(plate, 0.0), "cell_line": ContextValue(group["cell_line"], 0.0)}
                request = build_prediction_request(key, "endpoint", 0.0, (1.0,),
                    (ObservationBlock("vehicle_expression", 0.0, 0.0, controls, card.target_features),),
                    (Action("condition", 0.0, None, str(group["condition"]), 0.0, scheduled_at=0.0),), context,
                    observation_channels=card.observation_channels, action_channels=card.action_channels,
                    context_keys=card.context_keys, target_features=card.target_features)
                yield request, ObservedTarget(key, plate, "endpoint", (1.0,), card.target_features, (measured,))


def adapter():
    return TahoePlateEndpoint()
