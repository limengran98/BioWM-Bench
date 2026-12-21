"""Expose the origin-frame reveal on the frozen M02 length trajectories."""

from dataclasses import replace
from pathlib import Path

from .evidence import read_document
from .m02_benchmark import M02


VARIANT = "moma_length_origin_frame_reveal"
CONVERSION = "m02-moma-length-a4-v1"


class ObservationUpdate(M02):
    def read(self, manifest):
        pointer = read_document(manifest)
        if pointer.get("task") == "A4":
            manifest = Path(pointer["a1_fold"])
            if read_document(manifest)["fold"] != pointer["fold"]:
                raise ValueError("M02 A4 must use the corresponding A1 fold")
        return super().read(manifest)

    def data_card(self, manifest):
        card = super().data_card(manifest)
        if read_document(manifest).get("task") == "A4":
            return replace(card, allowed_tasks=("A4",), conversion_version=CONVERSION,
                           sampling_and_labeling_windows="Reveal only the origin measurement at the existing prediction time.")
        return card

    def task_card(self, manifest, task, variant):
        if task == "A1":
            return super().task_card(manifest, task, variant)
        if (task, variant) != ("A4", VARIANT) or read_document(manifest).get("task") != "A4":
            raise KeyError((task, variant))
        card = super().task_card(manifest, "A1", self.variant)
        return replace(card, task=task, variant=variant, version=CONVERSION, primary_metric="update_gain",
                       metric_options={**card.metric_options, "point_metric": "normalized_mae"},
                       feedback_or_selection={"update_window_minutes": self.frame_minutes, "paired_views": "paired_examples",
                                              "same_scoring_origin": True})

    def paired_examples(self, manifest, partition):
        self.task_card(manifest, "A4", VARIANT)
        for full, target in super().examples(manifest, "A1", self.variant, partition):
            hidden = tuple(row for row in full.observations if row.available_at < full.origin)
            yield replace(full, observations=hidden), full, target

    def examples(self, manifest, task, variant, partition):
        if task == "A1":
            yield from super().examples(manifest, task, variant, partition)
        else:
            self.task_card(manifest, task, variant)
            for _, full, target in self.paired_examples(manifest, partition):
                yield full, target


def adapter():
    return ObservationUpdate()
