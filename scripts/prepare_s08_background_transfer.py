"""Freeze a one-way S08 background transfer candidate from archived well metadata."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import yaml

from biowm.bergen_benchmark import write_json
from biowm.evidence import read_document
from biowm.grouped_prefix import checked_files
from biowm.interfaces import SplitMember, validate_splits
from biowm.s02_benchmark import digest
from biowm.s08_benchmark import ACQUISITIONS, ARCHIVE, ARCHIVE_ROOT, member_names
from scripts.run_s08_background_transfer import VARIANT


def archived_wells(archive, audit):
    groups, schedules = {}, {}
    for group, well_names in sorted(ACQUISITIONS.items()):
        directory = f"{ARCHIVE_ROOT}/{group}"
        raw = archive.read(f"{directory}/metadata.yaml")
        if sha256(raw).hexdigest() != audit["acquisitions"][group]["metadata_sha256"]:
            raise ValueError(f"S08 metadata changed for {group}")
        metadata = yaml.safe_load(raw)
        schedules[group] = metadata["pulses"]
        wells = metadata["wells"]
        if isinstance(wells, dict):
            wells = wells.values()
        entries, repeats = {}, defaultdict(list)
        for well in wells:
            member = f"{directory}/{well['path_tracks']}"
            condition = json.dumps(well.get("inhibitors"), separators=(",", ":"), sort_keys=True)
            if member in entries:
                raise ValueError(f"Duplicate S08 well {member}")
            entries[member] = condition
            repeats[condition].append(well["repetition"])
        if entries.keys() != set(member_names(group, well_names)) or len(repeats) != 4 or any(
                sorted(values) != [1, 2] for values in repeats.values()):
            raise ValueError(f"S08 well coverage or technical repeats differ for {group}")
        groups[group] = entries
    if len({tuple(schedule) for schedule in schedules.values()}) != 1:
        raise ValueError("S08 candidate requires the same recorded stimulus schedule in all acquisitions")
    return groups


def plan_for(payload, context_audit):
    baseline_path = payload / "runs/S08/a1-nuclear-prefix-v1/run-spec.json"
    baseline = read_document(baseline_path)
    audit = read_document(context_audit)
    manifest = payload / "data/manifests/S08.json"
    source, = checked_files(manifest, "S08", (ARCHIVE,))
    if (baseline["source"], baseline["task"], audit["source"], audit["archive_license"]) != (
            "S08", "A1", "S08", "CC-BY-4.0") or source.sha256 != baseline["file_sha256"][ARCHIVE] or (
            source.sha256 != audit["archive_sha256_from_frozen_a1"]):
        raise ValueError("S08 B candidate requires the same archived source as the accepted A1 protocol")

    source_days = sorted(group for group in ACQUISITIONS if group.endswith("-STE1"))
    target_days = sorted(group for group in ACQUISITIONS if group.endswith("-BEAS2B"))
    support, validation, *query = target_days
    if len(source_days) != 2 or len(query) != 2 or set(ACQUISITIONS) != set(source_days + target_days):
        raise ValueError("S08 B candidate requires two source acquisitions and four target acquisitions")
    split = {"train": source_days, "support": [support], "validation": [validation], "query": query}
    with ZipFile(source.local_path) as archive:
        groups = archived_wells(archive, audit)
    members = [SplitMember(well, partition, {"acquisition": group, "well": well})
               for partition, days in split.items() for group in days for well in groups[group]]
    validate_splits(members, ("acquisition", "well"))

    source_conditions = set().union(*(set(groups[group].values()) for group in source_days))
    support_conditions = set(groups[support].values())
    validation_conditions = set(groups[validation].values())
    query_conditions = {frozenset(groups[group].values()) for group in query}
    if len(query_conditions) != 1 or validation_conditions != support_conditions:
        raise ValueError("S08 target conditions differ across repeated planning strata")
    query_set = set(query_conditions.pop())
    by_novelty = {
        "background_changed_condition_seen_in_source": sorted(query_set & source_conditions),
        "condition_seen_only_in_target_support": sorted((query_set & support_conditions) - source_conditions),
        "condition_unseen_in_source_or_support": sorted(query_set - source_conditions - support_conditions),
    }
    if [len(conditions) for conditions in by_novelty.values()] != [1, 2, 1]:
        raise ValueError("S08 query conditions differ from the audited novelty strata")
    return {
        "source": "S08", "task": "B", "variant": VARIANT, "status": "candidate_split_frozen",
        "method": "B01", "required_accelerator": "NVIDIA H100",
        "archive_sha256": source.sha256, "context_audit_sha256": digest(context_audit),
        "baseline_a1_protocol_sha256": digest(baseline_path),
        "splits": split, "wells": groups, "query_condition_strata": by_novelty,
        "condition_encoding": "Canonical JSON of published inhibitors field; null when absent.",
        "stimulus_schedule_count": 1, "support_budgets_in_acquisitions": [0, 1],
        "forecast": {key: baseline[key] for key in ("frame_minutes", "history_frames", "horizon_frames",
                                                      "stride_frames", "observation_rule", "ridge")},
        "normalization": "Source training acquisitions only, fixed for both budgets and all partitions.",
        "adaptation": "Refit the same fixed ridge on source data plus the complete target support acquisition at budget 1.",
        "validation": "Report the independent target validation acquisition; fixed ridge requires no tuning on it.",
        "comparison": "Same-window last observation persistence.",
        "aggregation": "Within track, then tracks within well, wells within condition, conditions within acquisition and acquisitions within each query stratum.",
        "scope": "One-way cross-background forecasting with the recorded stimulus schedule fixed.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--context-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = plan_for(args.payload, args.context_audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, plan, freeze=True)
    print("S08 B froze 48 wells across six disjoint acquisitions", flush=True)


if __name__ == "__main__":
    main()
