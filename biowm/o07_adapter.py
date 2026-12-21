"""Expose the frozen O07 whole-transcriptome endpoint folds as dataset examples."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .bergen_benchmark import write_json
from .interfaces import (Action, DataCard, ObservationBlock, ObservedTarget, SourceCounts, SourceFile,
                         TaskCard, build_prediction_request)
from .o07_benchmark import KNOWN_TARGET, UNSEEN_TARGET, source_archive


ORIGIN = "GSE218566"
VERSION = "GSE218566-GSM6752591"
CONVERSION = "o07-whole-transcriptome-v1"
LICENSE = "NCBI GEO public data use terms"
VARIANT = UNSEEN_TARGET
PARTITIONS = {"train": "fit", "support-1": "support-1", "support-2": "support-2", "test": "query"}
EVALUATION_ROLES = ("query", "support-1", "support-2")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(acquisition, output):
    _, archive_hash = source_archive(acquisition)
    spec_path = output / "run-spec.json"
    spec = json.loads(spec_path.read_text())
    known_target = spec["variant"] == KNOWN_TARGET
    if spec["source"] != "O07" or spec["variant"] not in (VARIANT, KNOWN_TARGET) or spec["archive_sha256"] != archive_hash:
        raise ValueError("O07 frozen folds do not match the verified GEO archive")
    if known_target and len(spec["folds"]) != 1:
        raise ValueError("O07 known-target splits share a single query cohort")
    query_panel = set()
    manifest_hash = checksum(spec_path)
    for fold, info in spec["folds"].items():
        test = set(info["query_targets" if known_target else "heldout_targets"])
        fit_targets = set(info["training_targets"])
        if test & query_panel or (test != fit_targets if known_target else bool(test & fit_targets)):
            raise ValueError("O07 target membership disagrees with its frozen variant")
        query_panel.update(test)
        stages = info["evaluation_points"]
        pools = [stages[role]["pool"] for role in EVALUATION_ROLES]
        if (pools != [spec["query_pool"], *spec["support_reveal_order"]] or len(set(pools)) != 3
                or set(info["initial_training_pools"]) & set(pools)):
            raise ValueError("O07 training, support and query pools overlap or are out of order")
        suffixes = ["fit", *(f"{role}-{kind}" for role in EVALUATION_ROLES for kind in ("inputs", "truth"))]
        if known_target:
            confirm_known_membership(info, pools)
            suffixes.append("validation")
        paths = [output / f"fold-{fold}.{suffix}.npz" for suffix in suffixes]
        if not all(path.is_file() for path in paths):
            raise ValueError("O07 is missing a frozen array file")
        write_json(output / f"dataset-fold-{fold}.json", {"acquisition_manifest": str(acquisition.resolve()),
                   "input_spec_sha256": manifest_hash, "fold": fold,
                   "matrix_sha256": {path.name: checksum(path) for path in paths}}, freeze=True)
    if len(query_panel) != spec["source_counts"]["query_panel_targets"]:
        raise ValueError("O07 folds do not cover the frozen query panel")


def confirm_known_membership(fold, evaluation_pools):
    validation = fold["validation"]
    fit_dates = {pool[:6] for pool in fold["initial_training_pools"]}
    validation_dates = {pool[:6] for pool in validation["pools"]}
    eval_dates = {pool[:6] for pool in evaluation_pools}
    if len(fit_dates) != 1 or len(validation_dates) != 1 or len(fit_dates | validation_dates | eval_dates) != 5:
        raise ValueError("O07 known-target partitions must use five disjoint collection dates")
    seen = set()
    fit = {"sampled_cell_ids": fold["training_sample_cell_ids"],
           "matched_control_cell_ids": fold["training_matched_control_ids"]}
    for role in (fit, validation, *fold["evaluation_points"].values()):
        samples = set(role["sampled_cell_ids"])
        controls = set(role["matched_control_cell_ids"])
        if (not samples or len(samples) != len(role["sampled_cell_ids"]) or samples & controls
                or len(role["sampled_cell_ids"]) != len(role["matched_control_cell_ids"])
                or seen & (samples | controls)):
            raise ValueError("O07 known-target partitions share cells or have invalid row membership")
        seen.update(samples | controls)


class O07Adapter:
    @staticmethod
    def load_fold(manifest):
        pointer = json.loads(manifest.read_text())
        acquisition = json.loads(Path(pointer["acquisition_manifest"]).read_text())
        record, = acquisition["files"]
        spec_path = manifest.parent / "run-spec.json"
        if checksum(spec_path) != pointer["input_spec_sha256"]:
            raise ValueError("O07 split differs from the frozen spec")
        spec = json.loads(spec_path.read_text())
        if (acquisition["acquisition_status"] != "acquired" or spec["archive_sha256"] != record["sha256"]
                or Path(record["path"]).stat().st_size != record["bytes"]):
            raise ValueError("O07 acquisition differs from the frozen archive")
        return pointer, record, spec, spec["folds"][pointer["fold"]]

    def data_card(self, manifest):
        _, record, spec, _ = self.load_fold(manifest)
        stats = spec["source_counts"]
        source = SourceFile(record["upstream_url"], Path(record["path"]), record["sha256"], "GEO supplementary archive")
        counts = SourceCounts(conditions=len(stats["target_groups"]), cells=stats["raw_cells"],
                              samples=len(stats["all_transcriptome_library_counts"]), task_instances=stats["query_panel_targets"])
        return DataCard("O07", ORIGIN, VERSION, CONVERSION, LICENSE, (source,), counts, "Homo sapiens",
                        {"expression": "log1p counts per 10,000 total UMIs"}, "assay_stage", ("sgRNA_readout_pool",),
                        "Unpaired endpoints with same-library no-target reference cells",
                        "Requested target and matched control expression visible at stage zero",
                        "Terminal transcriptome after genetic induction with a final two-hour labeling window",
                        "Matched controls from each whole-transcriptome library", "Cell, guide and library totals retained in the frozen spec",
                        ("B",), manifest)

    def task_card(self, manifest, task, variant):
        if task != "B" or variant not in (VARIANT, KNOWN_TARGET):
            raise KeyError((task, variant))
        _, _, spec, fold = self.load_fold(manifest)
        if variant != spec["variant"]:
            raise KeyError((task, variant))
        return TaskCard(task, variant, CONVERSION, "endpoint", variant, "budget_auc",
                        {"point_metric": "energy_distance", "aggregation": "target/fold", "support_budgets": tuple(spec["budgets"])},
                        ("no_target_expression",), (), ("genetic_target",), tuple(fold["features"]),
                        "assay_stage", (1.0,), (), {},
                        {"support_pools": tuple(spec["support_reveal_order"]), "budget_unit": spec["budget_unit"]})

    @staticmethod
    def load_array(manifest, pointer, suffix):
        filename = f"fold-{pointer['fold']}.{suffix}.npz"
        path = manifest.parent / filename
        if checksum(path) != pointer["matrix_sha256"][filename]:
            raise ValueError(f"O07 array differs from the frozen receipt: {filename}")
        with np.load(path, allow_pickle=False) as arrays:
            return dict(arrays)

    def examples(self, manifest, task, variant, partition):
        card = self.task_card(manifest, task, variant)
        pointer, _, _, fold = self.load_fold(manifest)
        if partition == "validation" and variant == KNOWN_TARGET:
            role = partition
        else:
            role = PARTITIONS[partition]
        if role in ("fit", "validation"):
            inputs = self.load_array(manifest, pointer, role)
            truth = inputs["expression"]
            labels = fold["training_targets"]
            if role == "fit":
                rows = len(fold["training_sample_cell_ids"])
                pool = "training-pools"
            else:
                rows = len(fold["validation"]["sampled_cell_ids"])
                pool = "validation-pools"
        else:
            inputs = self.load_array(manifest, pointer, f"{role}-inputs")
            truth = self.load_array(manifest, pointer, f"{role}-truth")["expression"]
            labels = fold["query_targets" if variant == KNOWN_TARGET else "heldout_targets"]
            point = fold["evaluation_points"][role]
            rows = len(point["sampled_cell_ids"])
            pool = point["pool"]
        names = card.target_features
        if (truth.shape != (rows, len(names)) or inputs["controls"].shape != truth.shape
                or inputs["targets"].shape != (rows,) or set(inputs["targets"]) != set(labels)):
            raise ValueError(f"O07 matrix axes do not match the frozen {partition} membership")
        scope = f"O07/{variant}" if variant == KNOWN_TARGET else "O07"
        for target in labels:
            selected = inputs["targets"] == target
            request_id = f"{scope}/{pointer['fold']}/{partition}/{target}"
            request = build_prediction_request(request_id, card.target_type, 0.0, (1.0,),
                (ObservationBlock("no_target_expression", 0.0, 0.0, inputs["controls"][selected], names),),
                (Action("genetic_target", 0.0, None, target, 0.0, scheduled_at=0.0),), {},
                observation_channels=card.observation_channels, action_channels=card.action_channels,
                context_keys=card.context_keys, target_features=names)
            yield request, ObservedTarget(request_id, f"{pool}/{target}", card.target_type, (1.0,), names, (truth[selected],))


def adapter():
    return O07Adapter()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    freeze(args.manifest, args.output)
