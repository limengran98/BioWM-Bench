"""Expose S07's paired observation views on the existing acquisition splits."""

from dataclasses import replace
from pathlib import Path

from .evidence import read_document
from .s07_benchmark import S07


VARIANT = "measured_origin_frame_reveal"
CONVERSION = "s07-measured-a4-v1"


class ObservationUpdate(S07):
    def read(self, manifest):
        pointer = read_document(manifest)
        if pointer.get("task") == "A4":
            manifest = Path(pointer["a1_fold"])
            if read_document(manifest)["fold"] != pointer["fold"]:
                raise ValueError("S07 A4 requires the corresponding A1 fold")
        return super().read(manifest)

    def data_card(self, manifest):
        card = super().data_card(manifest)
        if read_document(manifest).get("task") == "A4":
            return replace(card, allowed_tasks=("A4",), conversion_version=CONVERSION,
                           sampling_and_labeling_windows="Reveal the origin observation before scoring the same four future frames.")
        return card

    def task_card(self, manifest, task, variant):
        if task == "A1":
            return super().task_card(manifest, task, variant)
        if (task, variant) != ("A4", VARIANT) or read_document(manifest).get("task") != "A4":
            raise KeyError((task, variant))
        card = super().task_card(manifest, "A1", self.variant)
        return replace(card, task=task, variant=variant, version=CONVERSION, primary_metric="update_gain",
                       metric_options={**card.metric_options, "point_metric": "normalized_mae"},
                       feedback_or_selection={"update_window_minutes": self.frame_minutes,
                                              "paired_views": "paired_examples", "same_scoring_origin": True})

    def paired_examples(self, manifest, partition):
        self.task_card(manifest, "A4", VARIANT)
        for full, truth in super().examples(manifest, "A1", self.variant, partition):
            hidden = replace(full, observations=tuple(obs for obs in full.observations if obs.available_at < full.origin))
            yield hidden, full, truth

    def examples(self, manifest, task, variant, partition):
        if task == "A1":
            yield from super().examples(manifest, task, variant, partition)
        else:
            self.task_card(manifest, task, variant)
            for _, full, truth in self.paired_examples(manifest, partition):
                yield full, truth


def adapter():
    return ObservationUpdate()
