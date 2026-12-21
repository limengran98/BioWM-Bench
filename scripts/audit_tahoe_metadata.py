"""Audit pinned Tahoe metadata and plate coverage visible in verified Parquet shards."""

import argparse
from ast import literal_eval
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import isfinite
import json
from pathlib import Path

import pyarrow.parquet as pq

from acquire_share import atomic_json, verify


VEHICLE = "DMSO_TF"
VERIFIED = {"downloaded", "present", "reused"}
LIGHTWEIGHT_FILES = (
    "cell_line_metadata.parquet", "drug_metadata.parquet", "gene_metadata.parquet", "sample_metadata.parquet",
    "gene_vocabulary.json", "gene_vocabulary.jsonl",
)
OBS_METADATA = "metadata/obs_metadata.parquet"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sample_key(value):
    entries = literal_eval(value)
    if not isinstance(entries, list) or not entries:
        raise ValueError("Tahoe dosage metadata needs a nonempty list of conditions")
    cleaned = []
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 3:
            raise ValueError("Tahoe dose entries need compound, amount and unit")
        name, amount, unit = entry
        if not isinstance(name, str) or not isinstance(unit, str) or not isinstance(amount, (float, int)):
            raise ValueError("Invalid Tahoe concentration fields")
        if not name.strip() or not unit.strip() or not isfinite(amount) or amount < 0:
            raise ValueError("Invalid Tahoe concentration or compound label")
        cleaned.append((name.strip(), amount, unit.strip()))
    return tuple(sorted(cleaned))


def available(path, item, record):
    state = record.get("status")
    if state not in VERIFIED:
        return False
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        raise ValueError(f"Verified Tahoe file is missing or changed: {item['name']}")
    expected = item["upstream_checksum"]
    if expected.startswith("sha256:") and record.get("sha256") != expected.removeprefix("sha256:"):
        raise ValueError(f"Tahoe checksum receipt differs: {item['name']}")
    return True


def metadata(root, items):
    directory = root / "metadata"
    hashes = {}
    for name in LIGHTWEIGHT_FILES:
        item = items[f"metadata/{name}"]
        digest = verify(directory / name, item)
        if not digest:
            raise ValueError(f"Tahoe metadata did not match its published checksum: {name}")
        hashes[name] = {"sha256": digest, "bytes": item["bytes"], "pin": item["upstream_checksum"]}
    samples = pq.read_table(directory / "sample_metadata.parquet").to_pylist()
    drugs = pq.read_table(directory / "drug_metadata.parquet").to_pylist()
    cells = pq.read_table(directory / "cell_line_metadata.parquet").to_pylist()
    genes = pq.read_table(directory / "gene_metadata.parquet").to_pylist()
    samples_by_key = {row["sample"]: row for row in samples}
    if len(samples_by_key) != len(samples) or None in samples_by_key:
        raise ValueError("Tahoe sample IDs are missing or repeated")

    plate_samples = Counter(row["plate"] for row in samples)
    control_wells = Counter(row["plate"] for row in samples if row["drug"] == VEHICLE)
    condition_plates, label_plates = defaultdict(set), defaultdict(set)
    units = Counter()
    for row in samples:
        condition = sample_key(row["drugname_drugconc"])
        if row["drug"] == VEHICLE:
            if any(amount != 0 for _, amount, _ in condition):
                raise ValueError("Expected zero dose for vehicle entries")
            continue
        condition_plates[condition].add(row["plate"])
        label_plates[row["drug"].strip()].add(row["plate"])
        units.update(unit for _, _, unit in condition)
    drug_names = {row["drug"].strip() for row in drugs}
    missing_labels = sorted(label_plates.keys() - drug_names)
    vocabulary = read(directory / "gene_vocabulary.json")
    gene_ids = {row["ensembl_id"]: row["token_id"] for row in genes}
    with (directory / "gene_vocabulary.jsonl").open(encoding="utf-8") as stream:
        gene_lines = [json.loads(line) for line in stream]
    vocab_lines = {row["ensembl_id"]: row["token_id"] for row in gene_lines}
    if vocabulary != gene_ids or gene_ids != vocab_lines or len(genes) != len(gene_ids) or len(gene_lines) != len(genes):
        raise ValueError("Tahoe gene tokens disagree between source metadata and vocabularies")
    cell_ids = {row["Cell_ID_Cellosaur"] for row in cells if row["Cell_ID_Cellosaur"]}
    return samples_by_key, cell_ids, {
        "verified_files": hashes,
        "samples": len(samples), "plates": len(plate_samples), "sample_rows_by_plate": dict(plate_samples),
        "vehicle_wells_by_plate": dict(control_wells),
        "drug_metadata_rows": len(drugs), "distinct_drug_table_labels": len(drug_names),
        "nonvehicle_sample_labels": len(label_plates), "unmatched_nonvehicle_labels": missing_labels,
        "unique_nonvehicle_dose_conditions": len(condition_plates), "nonvehicle_dose_units": dict(units),
        "nonvehicle_conditions_by_plate_count": dict(Counter(map(len, condition_plates.values()))),
        "nonvehicle_labels_by_plate_count": dict(Counter(map(len, label_plates.values()))),
        "annotated_cell_line_rows": len(cells), "annotated_cellosaurus_ids": len(cell_ids),
        "vocabulary_ensembl_ids": len(gene_ids), "distinct_gene_tokens": len(set(gene_ids.values())),
        "sample_columns": list(samples[0]),
    }


def shard_plate_counts(path):
    with pq.ParquetFile(path) as file:
        index = file.schema.names.index("plate")
        counts = Counter()
        for group in range(file.num_row_groups):
            row_group = file.metadata.row_group(group)
            stats = row_group.column(index).statistics
            if stats is not None and stats.has_min_max and stats.min == stats.max and stats.null_count == 0:
                counts[stats.min] += row_group.num_rows
            else:
                counts.update(file.read_row_group(group, columns=["plate"])["plate"].to_pylist())
        if sum(counts.values()) != file.metadata.num_rows or None in counts:
            raise ValueError(f"Could not reconcile Tahoe plate rows in {path.name}")
        return counts


def sampled_joins(paths, samples, cells):
    identifiers = set()
    plate_lines = defaultdict(set)
    repeats = 0
    rows = 0
    samples_seen = set()
    for path in sorted(paths):
        table = pq.read_table(path, columns=["plate", "sample", "drug", "cell_line_id", "BARCODE_SUB_LIB_ID"])
        for row in table.to_pylist():
            sample = samples[row["sample"]]
            if (sample["plate"], sample["drug"].strip()) != (row["plate"], row["drug"].strip()):
                raise ValueError(f"Tahoe sample or plate join differs in {path.name}")
            if row["cell_line_id"] not in cells:
                raise ValueError(f"An unannotated cell line ID occurs in {path.name}")
            identifier = row["BARCODE_SUB_LIB_ID"]
            if not identifier:
                raise ValueError(f"An empty cell identifier occurs in {path.name}")
            repeats += identifier in identifiers
            identifiers.add(identifier)
            plate_lines[row["plate"]].add(row["cell_line_id"])
            samples_seen.add(row["sample"])
            rows += 1
    distinct = set().union(*plate_lines.values())
    return {"sampled_shards": [path.name for path in sorted(paths)], "sampled_expression_rows": rows,
            "sampled_unique_sample_ids": len(samples_seen), "sampled_distinct_cell_line_ids": len(distinct),
            "sampled_cell_line_ids_per_plate": {plate: len(ids) for plate, ids in plate_lines.items()},
            "sampled_duplicate_cell_identifiers": repeats}


def audit(plan, payload, workers):
    root = payload / "data/raw/O09"
    source = plan["sources"]["O09"]
    items = {item["name"]: item for item in source["files"]}
    ledger = read(payload / "acquisition-status.json") | read(payload / "acquisition-supplemental.json")
    samples, cells, facts = metadata(root, items)
    observed = available(root / OBS_METADATA, items[OBS_METADATA], ledger.get(f"O09/{OBS_METADATA}", {}))
    expression = [item for item in items.values() if item["name"].startswith("data/")]
    present = [root / item["name"] for item in expression
               if available(root / item["name"], item, ledger.get(f"O09/{item['name']}", {}))]
    total, files_by_plate, examples = Counter(), Counter(), {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, counts in zip(present, pool.map(shard_plate_counts, present), strict=True):
            for plate in counts:
                if plate not in facts["sample_rows_by_plate"]:
                    raise ValueError(f"The Tahoe shard {path.name} contains an unknown plate")
                examples.setdefault(plate, path)
                files_by_plate[plate] += 1
            total.update(counts)
    joins = sampled_joins(set(examples.values()), samples, cells)
    return {"source": "O09", "scope": "pinned metadata and locally verified expression shards",
            "audited_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "verified_expression_shards": len(present), "planned_expression_shards": len(expression),
            "verified_observation_metadata": observed,
            "observed_expression_rows_by_plate": dict(total), "verified_shards_by_plate": dict(files_by_plate),
            **facts, **joins}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = audit(read(args.plan), args.payload.resolve(), args.workers)
    output = args.payload / "data/manifests/O09.metadata-audit.json"
    atomic_json(output, result)
    print(f"Audited Tahoe metadata and {result['verified_expression_shards']} verified expression shards", flush=True)


if __name__ == "__main__":
    main()
