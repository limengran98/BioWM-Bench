"""Expose paired S02 visibility views at one fixed scoring origin."""

from dataclasses import replace

from .evidence import read_document
from .s02_benchmark import S02Adapter, VARIANT as A1_VARIANT


VARIANT = "binary_recent_five_reveal"
CONVERSION = "s02-binary-a4-v1"
REVEAL_MINUTES = 5


class S02ObservationUpdate(S02Adapter):
    def data_card(self, manifest):
        card = super().data_card(manifest)
        if read_document(manifest).get("task") != "A4":
            return card
        return replace(card, conversion_version=CONVERSION, allowed_tasks=("A4",),
                       action_clock_and_visibility="Both views see the same announced binary light schedule.",
                       sampling_and_labeling_windows="Both views score the same 15 future one-minute frames. "
                       "At the scoring origin, the update reveals the last five one-minute observations.")

    def task_card(self, manifest, task, variant):
        if task == "A1":
            return super().task_card(manifest, task, variant)
        if (task, variant) != ("A4", VARIANT) or read_document(manifest).get("task") != "A4":
            raise KeyError((task, variant))
        card = super().task_card(manifest, "A1", A1_VARIANT)
        return replace(card, task="A4", variant=VARIANT, version=CONVERSION, primary_metric="update_gain",
                       metric_options={**card.metric_options, "point_metric": "normalized_mae"},
                       feedback_or_selection={"update_window_minutes": REVEAL_MINUTES,
                                              "paired_views": "paired_examples", "same_scoring_origin": True})

    def paired_examples(self, manifest, partition):
        self.task_card(manifest, "A4", VARIANT)
        for updated, target in super().examples(manifest, "A1", A1_VARIANT, partition):
            cutoff = updated.origin - REVEAL_MINUTES
            frozen = replace(updated, observations=tuple(row for row in updated.observations if row.available_at <= cutoff))
            yield frozen, updated, target

    def examples(self, manifest, task, variant, partition):
        if task == "A1":
            yield from super().examples(manifest, task, variant, partition)
        else:
            self.task_card(manifest, task, variant)
            for _, updated, target in self.paired_examples(manifest, partition):
                yield updated, target


def adapter():
    return S02ObservationUpdate()
