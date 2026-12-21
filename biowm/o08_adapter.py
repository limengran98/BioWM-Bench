"""Expose the frozen, held-out O08 combination assay through the dataset interface."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .bergen_benchmark import write_json
from .interfaces import (Action, ContextValue, DataCard, ObservationBlock, ObservedTarget, SourceCounts,
                         SourceFile, TaskCard, build_prediction_request)
from .o08_benchmark import CONTROL, checked_records


ORIGIN = "GSE206741"
VERSION = "GSE206741-processed-counts"
CONVERSION = "o08-combination-endpoint-v1"
LICENSE = "NCBI GEO public data use terms"
VARIANT = "combo_endpoint_heldout_combination"
PARTITIONS = {"train": "fit", "support-1": "support-1", "support-2": "support-2", "test": "query"}
STAGES = ("query", "support-1", "support-2")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(acquisition, output):
    _, hashes = checked_records(acquisition)
    spec_path = output / "run-spec.json"
    spec = json.loads(spec_path.read_text())
    if (spec["source"], spec["origin"], spec["variant"], spec["sha256_by_file"]) != ("O08", ORIGIN, VARIANT, hashes):
        raise ValueError("O08 split does not match its three verified GEO files")
    spec_hash = checksum(spec_path)
    all_heldout = set()
    pending = {}
    for fold, data in spec["folds"].items():
        candidates = set(data["all_heldout_combinations"])
        supported = data["scored_two_seen_combinations"]
        eligibility = data["initially_seen_constituents"]
        if (candidates & all_heldout or set(eligibility) != candidates
                or set(supported) != {arm for arm, count in eligibility.items() if count == 2}):
            raise ValueError("O08 held-out allocation or scored combination eligibility differs from the protocol")
        all_heldout.update(candidates)
        points = data["evaluation_points"]
        fit_wells = set(data["training_wells"])
        observed = set(fit_wells)
        for role in STAGES:
            wells = set(points[role]["wells"])
            if len(wells) != len(supported) or observed & wells or points[role]["control_well"] in wells:
                raise ValueError(f"O08 measured treatment wells overlap or are incomplete for {role}")
            observed.update(wells)
        if points["query"]["control_well"] in fit_wells:
            raise ValueError("O08 held-out DMSO query well appears in fitting")
        inputs = sorted(output.glob(f"fold-{fold}.*.npz"))
        if len(inputs) != 7:
            raise ValueError("O08 requires seven frozen array files per fold")
        pending[fold] = {"acquisition_manifest": str(acquisition.resolve()), "fold": fold,
                         "input_spec_sha256": spec_hash,
                         "matrix_sha256": {path.name: checksum(path) for path in inputs}}
    if len(all_heldout) != spec["source_counts"]["unique_combinations"]:
        raise ValueError("O08 folds do not cover the released combination panel")
    for fold, receipt in pending.items():
        write_json(output / f"dataset-fold-{fold}.json", receipt, freeze=True)


class O08Adapter:
    @staticmethod
    def load_fold(manifest):
        pointer = json.loads(manifest.read_text())
        acquisition = json.loads(Path(pointer["acquisition_manifest"]).read_text())
        spec_path = manifest.parent / "run-spec.json"
        if checksum(spec_path) != pointer["input_spec_sha256"]:
            raise ValueError("O08 split differs from the frozen spec")
        spec = json.loads(spec_path.read_text())
        records = acquisition["files"]
        if (acquisition["acquisition_status"] != "acquired"
                or {Path(row["path"]).name: row["sha256"] for row in records} != spec["sha256_by_file"]
                or any(Path(row["path"]).stat().st_size != row["bytes"] for row in records)):
            raise ValueError("O08 acquisition differs from the frozen files")
        return pointer, records, spec, spec["folds"][pointer["fold"]]

    def data_card(self, manifest):
        _, records, spec, _ = self.load_fold(manifest)
        stats = spec["source_counts"]
        files = tuple(SourceFile(row["upstream_url"], Path(row["path"]), row["sha256"], "GEO processed attachment")
                      for row in records)
        counts = SourceCounts(conditions=stats["unique_arms"], cells=stats["cells_in_matrix"], samples=stats["wells"],
                              task_instances=sum(len(row["scored_two_seen_combinations"]) for row in spec["folds"].values()))
        return DataCard("O08", ORIGIN, VERSION, CONVERSION, LICENSE, files, counts, "Homo sapiens",
                        {"expression": "log1p counts per 10,000 total UMIs"}, "assay_stage", ("well", "combination"),
                        "Unpaired endpoint populations with measured DMSO context wells",
                        "Simultaneous treatment identities and DMSO abundance visible at stage zero",
                        "Single terminal assay with ordered support reveal stages", "One A549 background",
                        "All condition and well counts retained in the frozen spec", ("B",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("B", VARIANT):
            raise KeyError((task, variant))
        _, _, spec, details = self.load_fold(manifest)
        return TaskCard(task, variant, CONVERSION, "endpoint", "heldout_combination_and_well", "budget_auc",
                        {"point_metric": "energy_distance", "aggregation": "condition/fold",
                         "support_budgets": tuple(spec["budget_levels_per_combination"])},
                        ("DMSO_expression",), ("cell_line",), ("compound",), tuple(details["features"]),
                        "assay_stage", (1.0,), (), {},
                        {"budget_unit": spec["budget_unit"], "support_order": ("support-1", "support-2"),
                         "eligible_combinations": tuple(details["scored_two_seen_combinations"])})

    @staticmethod
    def load_arrays(manifest, pointer, suffix):
        filename = f"fold-{pointer['fold']}.{suffix}.npz"
        path = manifest.parent / filename
        if checksum(path) != pointer["matrix_sha256"][filename]:
            raise ValueError(f"O08 array differs from the frozen receipt: {filename}")
        with np.load(path, allow_pickle=False) as arrays:
            return dict(arrays)

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        pointer, _, _, details = self.load_fold(manifest)
        role = PARTITIONS[partition]
        if role == "fit":
            inputs = self.load_arrays(manifest, pointer, role)
            truth = inputs["expression"]
            reference = truth[inputs["conditions"] == CONTROL]
            expected_wells = details["training_wells"]
        else:
            inputs = self.load_arrays(manifest, pointer, role + "-inputs")
            truth = self.load_arrays(manifest, pointer, role + "-truth")["expression"]
            reference = inputs["controls"]
            expected_wells = details["evaluation_points"][role]["wells"]
            if set(inputs["conditions"]) != set(details["scored_two_seen_combinations"]):
                raise ValueError("O08 scored arms do not match the frozen eligibility list")
        if (set(inputs["wells"]) != set(expected_wells) or len(inputs["conditions"]) != len(truth)
                or truth.shape[1] != len(card.target_features) or reference.shape[1] != len(card.target_features)
                or not len(reference) or (role != "fit" and reference.shape != truth.shape)):
            raise ValueError("O08 arrays differ from the frozen well or expression axes")
        names = card.target_features
        for well in sorted(expected_wells):
            mask = inputs["wells"] == well
            condition, = set(inputs["conditions"][mask])
            controls = reference if role == "fit" else reference[mask]
            agents = () if condition == CONTROL else tuple(condition.split("+"))
            request_id = f"O08/{pointer['fold']}/{partition}/{well}"
            actions = tuple(Action("compound", 0.0, None, name, 0.0, scheduled_at=0.0) for name in agents)
            request = build_prediction_request(request_id, card.target_type, 0.0, (1.0,),
                (ObservationBlock("DMSO_expression", 0.0, 0.0, controls, names),), actions,
                {"cell_line": ContextValue("A549", 0.0)}, observation_channels=card.observation_channels,
                action_channels=card.action_channels, context_keys=card.context_keys, target_features=names)
            yield request, ObservedTarget(request_id, str(well), card.target_type, (1.0,), names, (truth[mask],))


def adapter():
    return O08Adapter()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    freeze(args.manifest, args.output)
