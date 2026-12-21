"""Dataset interface for Tahoe's fixed-pool learning replay."""

from dataclasses import replace
from pathlib import Path

from .evidence import read_document
from .interfaces import Candidate
from .o02_benchmark import file_sha256
from .o09_adapter import FEEDBACK_VARIANT, TahoePlateEndpoint
from .o09_learning_replay import BUDGETS, ORDERS, VARIANT, schedules


CONVERSION = "tahoe-plate-task-d-learning-v1"
FEEDBACK_PARTITIONS = ("feedback_1", "feedback_2")


class TahoePlateLearning(TahoePlateEndpoint):
    def data_card(self, manifest):
        if read_document(manifest).get("task") != "D":
            return super().data_card(manifest)
        self.learning_fold(manifest)
        return replace(
            self.feedback_data_card(manifest), allowed_tasks=("D",), conversion_version=CONVERSION,
            backgrounds_and_controls="Independent feedback plates and an unseen query plate.",
        )

    def learning_fold(self, manifest):
        pointer = read_document(manifest)
        if pointer.get("task") != "D":
            raise ValueError("Tahoe D requires a learning replay fold pointer")
        plan_path = Path(pointer["selection_plan"])
        if file_sha256(plan_path) != pointer["selection_plan_sha256"]:
            raise ValueError("Tahoe D selection plan differs from the accepted plan")
        plan = read_document(plan_path)
        acquisition = Path(pointer["acquisition_manifest"])
        membership = acquisition.with_name("O09.frozen-plate-membership.json")
        _, _, spec, _, _ = self.load_fold(manifest, task="C", variant=FEEDBACK_VARIANT)
        plate = spec["query_plate"]
        frozen = plan["folds"][plate]
        groups = [i for i, group in enumerate(spec["groups"]) if group["cohort"] == "query"]
        expected_orders = {name: [list(pair) for pair in order] for name, order in schedules(plate, groups).items()}
        if ((plan["source"], plan["task"], plan["mode"], plan["variant"], tuple(plan["budgets"]), plan["unit_cost"])
                != ("O09", "D", "learning", VARIANT, BUDGETS, 1)
                or plan["frozen_membership_sha256"] != file_sha256(membership)
                or frozen["input_spec_sha256"] != pointer["reference_fold_sha256"]
                or frozen["groups"] != groups or frozen["measured_disclosures"] != 2 * len(groups)
                or frozen["schedules"] != expected_orders):
            raise ValueError(f"Tahoe D pool and budgets differ from the frozen query plate {plate}")
        return spec, frozen

    def task_card(self, manifest, task, variant):
        if task != "D":
            return super().task_card(manifest, task, variant)
        if variant != VARIANT:
            raise KeyError((task, variant))
        self.learning_fold(manifest)
        feedback = super().task_card(manifest, "C", FEEDBACK_VARIANT)
        return replace(
            feedback, task=task, variant=variant, version=CONVERSION, primary_metric="independent_query_gain",
            metric_options={"point_metric": "energy_distance", "budgets": BUDGETS, "aggregation": "group/plate"},
            feedback_or_selection={"mode": "learning", "orders": ORDERS, "query_partition": "test",
                                   "candidate_partitions": FEEDBACK_PARTITIONS,
                                   "budget_unit": "one measured group disclosure", "candidate_cost": 1},
        )

    def examples(self, manifest, task, variant, partition):
        if task == "D":
            self.task_card(manifest, task, variant)
            if partition not in ("test", *FEEDBACK_PARTITIONS):
                raise ValueError(f"Unknown Tahoe D partition {partition}")
            task, variant = "C", FEEDBACK_VARIANT
        yield from super().examples(manifest, task, variant, partition)

    def candidates(self, manifest):
        spec, plan = self.learning_fold(manifest)
        return tuple(Candidate(
            f"O09/{spec['query_plate']}/feedback_{reveal}/{group + 1}", plate, 1, {"group": group},
        ) for reveal, plate in enumerate(spec["feedback_plates"], 1) for group in plan["groups"])


def adapter():
    return TahoePlateLearning()
