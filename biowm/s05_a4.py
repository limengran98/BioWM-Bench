"""Expose the S05 origin frame without moving the prediction time."""

from dataclasses import replace
from pathlib import Path

from .evidence import read_document
from .s05_benchmark import FRAME_MINUTES, S05Adapter, VARIANT as A1_VARIANT


VARIANT = "two_channels_origin_frame_reveal"
CONVERSION = "s05-acquisition-origin-frame-v1"


class ObservationUpdate(S05Adapter):
    def _a1_fold(self, manifest):
        pointer = read_document(manifest)
        original = Path(pointer["a1_fold"])
        if pointer["task"] != "A4" or read_document(original)["fold"] != pointer["fold"]:
            raise ValueError("S05 A4 must use the corresponding frozen A1 fold")
        return original

    def data_card(self, manifest):
        if read_document(manifest).get("task") != "A4":
            return super().data_card(manifest)
        card = super().data_card(self._a1_fold(manifest))
        return replace(card, allowed_tasks=("A4",), conversion_version=CONVERSION,
                       sampling_and_labeling_windows="Reveal only the origin measurements at the existing prediction time.")

    def task_card(self, manifest, task, variant):
        if task == "A1":
            return super().task_card(manifest, task, variant)
        if (task, variant) != ("A4", VARIANT):
            raise KeyError((task, variant))
        card = super().task_card(self._a1_fold(manifest), "A1", A1_VARIANT)
        return replace(card, task=task, variant=variant, version=CONVERSION, primary_metric="update_gain",
                       metric_options={**card.metric_options, "point_metric": "normalized_mae"},
                       feedback_or_selection={"update_window_minutes": FRAME_MINUTES, "paired_views": "paired_examples",
                                              "same_scoring_origin": True, "sampling_unit": "imaging_acquisition"})

    def paired_examples(self, manifest, partition):
        original = self._a1_fold(manifest)
        for full, truth in super().examples(original, "A1", A1_VARIANT, partition):
            previous = tuple(obs for obs in full.observations if obs.available_at < full.origin)
            yield replace(full, observations=previous), full, truth

    def examples(self, manifest, task, variant, partition):
        if task == "A1":
            yield from super().examples(manifest, task, variant, partition)
        else:
            self.task_card(manifest, task, variant)
            for _, full, truth in self.paired_examples(manifest, partition):
                yield full, truth


def adapter():
    return ObservationUpdate()
