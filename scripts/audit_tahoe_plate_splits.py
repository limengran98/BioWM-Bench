"""Measure Tahoe leave-one-plate-out coverage in verified acquisition data."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from acquire_share import atomic_json, verify
from audit_tahoe_metadata import OBS_METADATA, VEHICLE, available, metadata, read, sample_key


COVERAGE = ("seen_dose", "new_dose_seen_label", "new_label")
JOIN_COLUMNS = ("plate", "sample", "drug", "cell_line_id")
OBSERVATION_COLUMNS = ("plate", "sample", "drug", "cell_line", "drugname_drugconc", "pass_filter")


def shard_counts(path, samples, cells):
    with pq.ParquetFile(path) as file:
        table = file.read(columns=list(JOIN_COLUMNS), use_threads=False)
        groups = table.group_by(list(JOIN_COLUMNS), use_threads=False).aggregate([("sample", "count")])
        counts = Counter()
        for row in groups.to_pylist():
            sample = samples.get(row["sample"])
            if (sample is None or row["drug"] is None or
                    (sample["plate"], sample["drug"].strip()) != (row["plate"], row["drug"].strip())):
                raise ValueError(f"Tahoe sample or plate join differs in {path.name}")
            line = row["cell_line_id"]
            if line not in cells:
                raise ValueError(f"Unannotated cell line in {path.name}")
            counts[row["sample"], line] += row["sample_count"]
        if sum(counts.values()) != file.metadata.num_rows:
            raise ValueError(f"Tahoe expression counts do not reconcile in {path.name}")
    return counts


def fold_coverage(samples, counts):
    treated = defaultdict(list)
    controls = defaultdict(list)
    dose_plates = defaultdict(set)
    label_plates = defaultdict(set)
    observed_lines = defaultdict(set)
    for sample, line in counts:
        observed_lines[sample].add(line)
    for sample, row in samples.items():
        plate, label = row["plate"], row["drug"].strip()
        if label == VEHICLE:
            controls[plate].append(sample)
            continue
        dose = sample_key(row["drugname_drugconc"])
        treated[plate].append((sample, label, dose))
        dose_plates[dose].add(plate)
        label_plates[label].add(plate)
    if set(treated) != set(controls) or any(len(wells) != 2 for wells in controls.values()):
        raise ValueError("Expected two DMSO sample IDs on every Tahoe plate")
    control_lines = {
        plate: observed_lines[first] & observed_lines[second]
        for plate, (first, second) in controls.items()
    }
    training_support = defaultdict(set)
    for plate, wells in treated.items():
        for sample, _, dose in wells:
            for line in observed_lines[sample] & control_lines[plate]:
                training_support[dose, line].add(plate)

    folds = {}
    for plate in sorted(treated, key=lambda name: int(name.removeprefix("plate"))):
        wells = dict.fromkeys(COVERAGE, 0)
        observed = dict.fromkeys(COVERAGE, 0)
        with_query_vehicle = dict.fromkeys(COVERAGE, 0)
        matched = 0
        for sample, label, dose in treated[plate]:
            if dose_plates[dose] - {plate}:
                category = "seen_dose"
            elif label_plates[label] - {plate}:
                category = "new_dose_seen_label"
            else:
                category = "new_label"
            lines = observed_lines[sample]
            lines_with_vehicle = lines & control_lines[plate]
            wells[category] += 1
            observed[category] += len(lines)
            with_query_vehicle[category] += len(lines_with_vehicle)
            matched += sum(bool(training_support[dose, line] - {plate}) for line in lines_with_vehicle)
        folds[plate] = {
            "treated_samples": wells,
            "query_cell_lines_with_both_vehicle_samples": len(control_lines[plate]),
            "observed_sample_cell_line_pairs": observed,
            "pairs_with_both_query_vehicle_samples": with_query_vehicle,
            "pairs_with_same_dose_and_both_vehicle_samples_on_query_and_training_plates": matched,
        }
    return folds


def acquisition_inputs(plan, payload):
    root = payload / "data/raw/O09"
    items = {item["name"]: item for item in plan["sources"]["O09"]["files"]}
    ledger = read(payload / "acquisition-status.json") | read(payload / "acquisition-supplemental.json")
    return root, items, ledger


def audit(plan, payload, workers):
    root, items, ledger = acquisition_inputs(plan, payload)
    samples, cells, facts = metadata(root, items)
    expression = [name for name in items if name.startswith("data/")]
    verified = sorted(name for name in expression if available(root / name, items[name], ledger.get(f"O09/{name}", {})))
    if not verified:
        raise ValueError("Expected at least one verified Tahoe expression shard")
    counts = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(lambda name: shard_counts(root / name, samples, cells), verified):
            counts.update(group)
    return {
        "audited_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "O09",
        "source_revision": plan["sources"]["O09"]["revision"],
        "scope": "pinned sample metadata and projected columns of verified expression shards",
        "verified_metadata": facts["verified_files"],
        "verified_observation_metadata": available(root / OBS_METADATA, items[OBS_METADATA], ledger.get(f"O09/{OBS_METADATA}", {})),
        "verified_expression_shards": len(verified),
        "planned_expression_shards": len(expression),
        "expression_shards": verified,
        "observed_expression_rows": sum(counts.values()),
        "folds": fold_coverage(samples, counts),
    }


def observation_counts(path, samples, cells):
    lookup = {
        key: (row["plate"], row["drug"].strip(), sample_key(row["drugname_drugconc"]))
        for key, row in samples.items()
    }
    parse_dose = lru_cache(maxsize=4096)(sample_key)
    quality_totals = Counter()
    full_counts = Counter()
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(columns=list(OBSERVATION_COLUMNS), batch_size=250_000, use_threads=False):
            groups = pa.Table.from_batches([batch]).group_by(list(OBSERVATION_COLUMNS), use_threads=False)
            for row in groups.aggregate([("sample", "count")]).to_pylist():
                sample, line = row["sample"], row["cell_line"]
                assigned = (row["plate"], row["drug"].strip(), parse_dose(row["drugname_drugconc"]))
                if assigned != lookup.get(sample) or line not in cells:
                    raise ValueError(f"Tahoe observation assignments differ for sample {sample!r}")
                quality = row["pass_filter"]
                if quality not in {"full", "minimal"}:
                    raise ValueError(f"Unrecognized Tahoe observation quality: {quality!r}")
                quality_totals[quality] += row["sample_count"]
                if quality == "full":
                    full_counts[sample, line] += row["sample_count"]
        if sum(quality_totals.values()) != file.metadata.num_rows:
            raise ValueError("Tahoe observation counts do not match the Parquet row count")
    return full_counts, quality_totals


def plate_membership(samples, counts, folds):
    sample_cells = defaultdict(dict)
    for (sample, line), count in sorted(counts.items()):
        sample_cells[sample][line] = count
    samples_by_plate = defaultdict(list)
    for sample, row in sorted(samples.items()):
        label = row["drug"].strip()
        samples_by_plate[row["plate"]].append({
            "sample": sample,
            "treatment": label,
            "dose_condition": sample_key(row["drugname_drugconc"]),
            "vehicle": label == VEHICLE,
            "full_quality_cells_by_cell_line": sample_cells[sample],
        })
    return {
        "samples_by_plate": dict(samples_by_plate),
        "folds": {
            plate: {"query_plate": plate, "train_plates": [other for other in folds if other != plate]}
            for plate in folds
        },
    }


def audit_observations(plan, payload, membership_path=None):
    root, items, ledger = acquisition_inputs(plan, payload)
    observation = root / OBS_METADATA
    item = items[OBS_METADATA]
    if not available(observation, item, ledger.get(f"O09/{OBS_METADATA}", {})):
        raise ValueError("Tahoe observation metadata has no verified receipt")
    digest = verify(observation, item)
    if not digest:
        raise ValueError("Tahoe observation metadata did not match its published checksum")
    samples, cells, facts = metadata(root, items)
    counts, quality = observation_counts(observation, samples, cells)
    folds = fold_coverage(samples, counts)
    revision = plan["sources"]["O09"]["revision"]
    result = {
        "audited_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "O09",
        "source_revision": revision,
        "scope": "pinned observation metadata with plate, sample, exact dose and cell-line assignments verified",
        "observation_sha256": digest,
        "observation_rows_by_quality": dict(quality),
        "fold_coverage_quality": "full",
        "folds": folds,
    }
    if membership_path is not None:
        membership = {
            "source": "O09",
            "source_revision": revision,
            "scope": "candidate independent-plate membership for full-quality observation metadata",
            "observation_sha256": digest,
            "sample_metadata_sha256": facts["verified_files"]["sample_metadata.parquet"]["sha256"],
            **plate_membership(samples, counts, folds),
        }
        atomic_json(membership_path, membership)
        result["candidate_membership"] = {
            "file": membership_path.name, "sha256": sha256(membership_path.read_bytes()).hexdigest(),
        }
    return result


def compare_full_expression(plan, payload, workers):
    result = audit(plan, payload, workers)
    observations = read(payload / "data/manifests/O09.observation-plate-split-audit.json")
    if (result["verified_expression_shards"] != result["planned_expression_shards"] or
            observations["source_revision"] != result["source_revision"] or
            result["observed_expression_rows"] != observations["observation_rows_by_quality"]["full"] or
            result["folds"] != observations["folds"]):
        raise ValueError("Tahoe full expression and observation plate coverage disagree")
    return result


def freeze_membership(plan, manifests):
    paths = {
        "acquisition": "O09.completion-verification.json",
        "identity": "O09.cell-identity-audit.json",
        "expression_coverage": "O09.full-expression-plate-split-audit.json",
        "observation_coverage": "O09.observation-plate-split-audit.json",
        "membership": "O09.observation-plate-membership.json",
    }
    documents, evidence = {}, {}
    for key, filename in paths.items():
        raw = (manifests / filename).read_bytes()
        evidence[key] = {"file": filename, "sha256": sha256(raw).hexdigest()}
        documents[key] = json.loads(raw)
    acquisition = documents["acquisition"]
    identity = documents["identity"]
    expression = documents["expression_coverage"]
    observations = documents["observation_coverage"]
    membership = documents["membership"]

    source = plan["sources"]["O09"]
    items = {item["name"]: item for item in source["files"]}
    revision = source["revision"]
    planned_expression = sorted(name for name in items if name.startswith("data/"))
    observation_pin = items[OBS_METADATA]["upstream_checksum"].removeprefix("sha256:")
    sample_pin = items["metadata/sample_metadata.parquet"]["upstream_checksum"].removeprefix("sha256:")
    if (acquisition["source"] != "O09" or acquisition["status"] != "acquired" or
            acquisition["verified_files"] != len(items) or len(acquisition["files"]) != len(items) or
            acquisition["verified_bytes"] != sum(item["bytes"] for item in items.values()) or
            {row["file"]: (row["bytes"], row["upstream_checksum"]) for row in acquisition["files"]} !=
            {name: (item["bytes"], item["upstream_checksum"]) for name, item in items.items()}):
        raise ValueError("Tahoe acquisition differs from the pinned release")
    for row in acquisition["files"]:
        pin = row["upstream_checksum"]
        matches = pin == f"sha256:{row['sha256']}"
        if pin.startswith("git-blob:"):
            matches = row["method"] == "independent_hash"
        if not matches:
            raise ValueError(f"Tahoe acquisition checksum differs for {row['file']}")
    if any(doc["source"] != "O09" or doc["source_revision"] != revision
           for doc in (identity, expression, observations, membership)):
        raise ValueError("Tahoe split receipts refer to different releases")
    if (any(doc["observation_sha256"] != observation_pin for doc in (identity, observations, membership)) or
            membership["sample_metadata_sha256"] != sample_pin or
            observations["candidate_membership"] != evidence["membership"]):
        raise ValueError("Tahoe membership differs from the observed, pinned inputs")

    full_rows = observations["observation_rows_by_quality"]["full"]
    if (identity["identity_comparison"] != "full_filter_release_matched" or
            identity["expression_rows"] != full_rows or identity["distinct_expression_ids"] != full_rows or
            identity["expression_matched_full_filter_ids"] != full_rows or
            expression["observed_expression_rows"] != full_rows or expression["folds"] != observations["folds"] or
            any(doc["expression_shards"] != planned_expression for doc in (identity, expression))):
        raise ValueError("Tahoe full expression and observation coverage has not been reconciled")

    plates, folds = membership["samples_by_plate"], membership["folds"]
    if set(plates) != set(folds) or set(plates) != set(expression["folds"]):
        raise ValueError("Tahoe fold coverage and membership disagree on the plates")
    samples = [row["sample"] for rows in plates.values() for row in rows]
    cells = {plate: sum(sum(row["full_quality_cells_by_cell_line"].values()) for row in rows)
             for plate, rows in plates.items()}
    if len(samples) != len(set(samples)) or sum(cells.values()) != full_rows:
        raise ValueError("Tahoe split loses or duplicates samples or cells")
    for plate, fold in folds.items():
        train = fold["train_plates"]
        if fold["query_plate"] != plate or len(train) != len(plates) - 1 or set(train) != set(plates) - {plate}:
            raise ValueError(f"Invalid Tahoe training or query plate membership for {plate}")

    return {
        "source": "O09", "source_revision": revision, "status": "plate_membership_frozen",
        "scope": "Group membership for the full-quality expression cohort",
        "acquired_files": acquisition["verified_files"], "acquired_bytes": acquisition["verified_bytes"],
        "expression_shards": len(planned_expression), "samples": len(samples), "expression_rows": full_rows,
        "observation_rows": identity["observation_rows"],
        "observation_only_minimal_filter_ids": identity["observation_only_minimal_filter_ids"],
        "identity_comparison": identity["identity_comparison"],
        "folds": {plate: {**fold, "query_cells": cells[plate], "query_samples": len(plates[plate])}
                  for plate, fold in folds.items()},
        "coverage_by_fold": expression["folds"],
        "evidence": evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--observations", action="store_true", help="Use the full-quality cohort in the verified observation table")
    mode.add_argument("--compare-observations", action="store_true", help="Recompute the full expression plate coverage and compare it with observations")
    mode.add_argument("--freeze-membership", action="store_true", help="Bind the reconciled release and plate membership in one receipt")
    parser.add_argument("--membership", action="store_true", help="Write the candidate independent-plate membership from observations")
    args = parser.parse_args()
    if args.membership and not args.observations:
        parser.error("--membership requires --observations")
    payload = args.payload.resolve()
    plan = read(args.plan)
    manifests = payload / "data/manifests"
    if args.freeze_membership:
        result = freeze_membership(plan, manifests)
        atomic_json(manifests / "O09.frozen-plate-membership.json", result)
        print(f"Froze {len(result['folds'])} Tahoe plate folds and {result['expression_rows']:,} cells", flush=True)
        return
    if args.compare_observations:
        result = compare_full_expression(plan, payload, args.workers)
        atomic_json(manifests / "O09.full-expression-plate-split-audit.json", result)
        print(f"Matched {len(result['folds'])} Tahoe plate folds and {result['observed_expression_rows']:,} cells", flush=True)
        return
    if args.observations:
        membership = manifests / "O09.observation-plate-membership.json" if args.membership else None
        result = audit_observations(plan, payload, membership)
        atomic_json(manifests / "O09.observation-plate-split-audit.json", result)
        print(f"Audited {len(result['folds'])} Tahoe plate folds from the verified observation metadata", flush=True)
        return
    result = audit(plan, payload, args.workers)
    atomic_json(manifests / "O09.plate-split-audit.json", result)
    print(f"Audited {len(result['folds'])} Tahoe plate folds and {result['verified_expression_shards']} expression shards", flush=True)


if __name__ == "__main__":
    main()
