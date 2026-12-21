"""Expose the two frozen O03 task preparations through the source registry."""

from .evidence import read_document
from .o03_benchmark import O03Adapter
from .o03_perturbation import O03Perturbation


class O03Tasks:
    def __init__(self):
        self.adapters = {"A2": O03Adapter(), "B": O03Perturbation()}

    def data_card(self, manifest):
        task = read_document(manifest.parent / "run-spec.json")["task"]
        return self.adapters[task].data_card(manifest)

    def task_card(self, manifest, task, variant):
        return self.adapters[task].task_card(manifest, task, variant)

    def examples(self, manifest, task, variant, partition):
        return self.adapters[task].examples(manifest, task, variant, partition)


def adapter():
    return O03Tasks()
