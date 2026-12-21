"""Dataset interface for S09 trajectory and same-cell protein endpoints."""

from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from .evidence import read_document
from .interfaces import DataCard, Observation, ObservedTarget, SourceCounts, TaskCard, build_prediction_request
from .s02_benchmark import digest
from .s09_benchmark import MINIMUM_PREFIX_FRAMES, REPLICATES, S09, replicate_evidence
from .s09_paired_models import load_frozen_pairs


VARIANT = "fret_to_paired_protein"
CONVERSION = "s09-same-cell-a3-v1"


def cell_indices(source, audit, group):
    """Recover raw track identities in the order used by the frozen array reader."""
    replicate = audit["replicate"]
    indices = []
    with h5py.File(source.local_path, "r") as archive:
        wells = archive[f"d{replicate}"][()].ravel()
        for item in sorted(audit["wells"], key=lambda entry: entry["well"]):
            slot = item["well"]
            well = archive[wells[slot - 1]]
            prefix = well["data"]["ekar"][:MINIMUM_PREFIX_FRAMES]
            visible = np.isfinite(prefix).all(axis=0)
            raw_ids = well["cellindex"][()].ravel()[visible]
            if (not np.array_equal(prefix[:, visible].T, group.features[group.wells == slot]) or
                    len(np.unique(raw_ids)) != len(raw_ids) or not np.isfinite(raw_ids).all() or
                    not np.equal(raw_ids, np.floor(raw_ids)).all() or (raw_ids <= 0).any()):
                raise ValueError(f"S09 {group.id} well {slot} has inconsistent same-cell ordering")
            indices.append(raw_ids.astype(np.int64))
    result = np.concatenate(indices)
    if len(result) != len(group.wells):
        raise ValueError(f"S09 {group.id} lacks one aligned identity per observed prefix")
    return result


@lru_cache(maxsize=1)
def paired_source(store):
    baseline, spec, groups = load_frozen_pairs(store)
    files, indices = [], {}
    for replicate in REPLICATES:
        file, audit = replicate_evidence(store, replicate)
        name = f"replicate-{replicate}"
        indices[name] = cell_indices(file, audit, groups[name])
        files.append(file)
    return baseline, spec, groups, tuple(files), indices


class S09Adapter(S09):
    def paired_split(self, manifest):
        pointer = read_document(manifest)
        acquisition = Path(pointer["acquisition_manifest"]).resolve()
        archive = read_document(acquisition)
        if (pointer.get("task"), archive["source_id"], archive["acquisition_status"], archive["verified_files"]) != (
                "A3", "S09", "acquired", 2):
            raise ValueError("S09 A3 requires the accepted Figshare acquisition")
        baseline, spec, groups, files, indices = paired_source(acquisition.parents[3])
        if pointer["baseline_protocol_sha256"] != digest(baseline / "run-spec.json"):
            raise ValueError("S09 A3 descriptor does not bind the audited protocol")
        assignments = spec["splits"][str(pointer["fold"])]
        held_out, = (name for name, part in assignments.items() if part == "test")
        if held_out != pointer["held_out"]:
            raise ValueError("S09 A3 held-out replicate disagrees with its descriptor")
        return spec, groups, files, indices, assignments

    def data_card(self, manifest):
        if read_document(manifest).get("task") != "A3":
            return super().data_card(manifest)
        spec, groups, files, _, _ = self.paired_split(manifest)
        counts = SourceCounts(independent_experiments=len(groups),
                              samples=sum(len(np.unique(group.wells)) for group in groups.values()),
                              cells=sum(len(group.features) for group in groups.values()),
                              paired_cells=sum(int(np.isfinite(group.targets).any(axis=1).sum()) for group in groups.values()),
                              task_instances=len(spec["splits"]))
        units = {"EKAR": self.units[0], **{row[0]: "published protein fluorescence" for row in spec["marker_columns"]}}
        return DataCard(self.source, self.origin, self.version, CONVERSION, self.license, files, counts, self.species,
                        units, "assay_stage_index", ("replicate", "well", "cellindex"),
                        "Live history and fixed protein measurement aligned by the author same-cell movie row.",
                        "Only the observed FRET prefix is visible.", "Live frames sampled every six minutes.",
                        "One whole acquisition replicate is held out per fold.",
                        "Each target readout is scored where intensity and same-round coordinates were measured.",
                        ("A3",), manifest)

    def task_card(self, manifest, task, variant):
        if task == "A1":
            return super().task_card(manifest, task, variant)
        if (task, variant) != ("A3", VARIANT):
            raise KeyError((task, variant))
        spec, _, _, _, _ = self.paired_split(manifest)
        labels = tuple(row[0] for row in spec["marker_columns"])
        return TaskCard(task, variant, CONVERSION, "paired", "held_out_replicate", "normalized_mae",
                        {"normalization": "training-only IQR divided by standard-normal IQR",
                         "aggregation": "cells within well, wells within readout, readouts within replicate"},
                        self.features, (), (), labels, "assay_stage_index", (1.0,),
                        (float(spec["history_frames"] - 1),), {"target_stage": "fixed protein assay",
                         "frames_minutes_apart": self.frame_minutes, "target_elapsed_minutes": None})

    def examples(self, manifest, task, variant, partition):
        if task == "A1":
            yield from super().examples(manifest, task, variant, partition)
            return
        card = self.task_card(manifest, task, variant)
        if partition not in ("train", "test"):
            raise ValueError(f"Unknown S09 A3 partition {partition}")
        spec, groups, _, indices, assignments = self.paired_split(manifest)
        frames = spec["history_frames"]
        target_stage = (float(frames),)
        for name, group in groups.items():
            if assignments[name] != partition:
                continue
            for well, track, history, target in zip(group.wells, indices[name], group.features, group.targets, strict=True):
                cell = f"{name}/well-{well}/cell-{track}"
                observed = (Observation(self.features[0], float(i), float(i), float(value), cell)
                            for i, value in enumerate(history))
                request = build_prediction_request(cell, "paired", float(frames - 1), target_stage, observed, (), {},
                    observation_channels=self.features, action_channels=(), context_keys=(), target_features=card.target_features)
                values = tuple(float(value) if np.isfinite(value) else None for value in target)
                yield request, ObservedTarget(cell, name, "paired", target_stage, card.target_features, (values,), pair_id=cell)


def adapter():
    return S09Adapter()
