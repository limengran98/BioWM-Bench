"""Expose paired M01 visibility at the original per-cell forecast timestamp."""

from dataclasses import replace
from pathlib import Path

from . import m01_benchmark as a1
from .evidence import read_document


VARIANT = "sfp1_origin_frame_reveal"
CONVERSION = "m01-sfp1-a4-v1"


class ObservationUpdate(a1.M01Adapter):
    def _read(self, manifest):
        pointer = read_document(manifest)
        if pointer.get("task") == "A4":
            manifest = Path(pointer["a1_fold"])
            if read_document(manifest)["held_out"] != a1.REPLICATES[pointer["fold"] - 1]:
                raise ValueError("M01 reveal must use the corresponding A1 acquisition")
        return super()._read(manifest)

    def data_card(self, manifest):
        card = super().data_card(manifest)
        if read_document(manifest).get("task") == "A4":
            return replace(card, allowed_tasks=("A4",), conversion_version=CONVERSION,
                           sampling_and_labeling_windows="Reveal the origin-frame record on the same per-cell clock.")
        return card

    def task_card(self, manifest, task, variant):
        if task == "A1":
            return super().task_card(manifest, task, variant)
        if (task, variant) != ("A4", VARIANT) or read_document(manifest).get("task") != "A4":
            raise KeyError((task, variant))
        card = super().task_card(manifest, "A1", a1.VARIANT)
        return replace(card, task=task, variant=variant, version=CONVERSION, primary_metric="update_gain",
                       metric_options={**card.metric_options, "point_metric": "normalized_mae"},
                       feedback_or_selection={"update_window_minutes": a1.FRAME_MINUTES,
                                              "paired_views": "paired_examples", "same_scoring_origin": True})

    def paired_examples(self, manifest, partition):
        self.task_card(manifest, "A4", VARIANT)
        for full, truth in super().examples(manifest, "A1", a1.VARIANT, partition):
            seen = tuple(item for item in full.observations if item.available_at < full.origin)
            yield replace(full, observations=seen), full, truth

    def examples(self, manifest, task, variant, partition):
        if task == "A1":
            yield from super().examples(manifest, task, variant, partition)
        else:
            self.task_card(manifest, task, variant)
            for _, full, truth in self.paired_examples(manifest, partition):
                yield full, truth


def adapter():
    return ObservationUpdate()
