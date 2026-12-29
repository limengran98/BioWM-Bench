"""Check Tahoe cell identity and plate leakage in locally verified Parquet files."""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import sleep

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

from acquire_share import atomic_json, verify
from audit_tahoe_metadata import OBS_METADATA, VERIFIED, available, read


ID = "BARCODE_SUB_LIB_ID"
EXPRESSION_COLUMNS = [ID, "plate", "sample", "cell_line_id"]
OBSERVATION_COLUMNS = [ID, "plate", "sample", "cell_line", "pass_filter"]
RESULT = "O09.cell-identity-audit.json"
PROGRESS = "O09.cell-identity-progress.json"
TSV = csv.WriteOptions(include_header=False, delimiter="\t", quoting_style="none")
COUNTERS = (
    "expression_rows", "distinct_expression_ids", "duplicate_expression_ids",
    "cross_plate_ids", "cross_sample_ids", "cross_cell_line_ids",
    "observation_rows", "distinct_observation_ids", "duplicate_observation_ids",
    "expression_only_ids", "observation_only_ids",
)
OBSERVATION_COUNTERS = (
    "observation_full_filter_rows", "observation_minimal_filter_rows", "observation_other_filter_rows",
    "expression_matched_full_filter_ids", "expression_matched_minimal_filter_ids",
    "observation_only_full_filter_ids", "observation_only_minimal_filter_ids",
    "expression_observation_group_mismatches",
)
COUNT_SORTED_IDS = r"""
function finish_group() {
    if (expr) {
        expr_ids++
        duplicate_expr += (expr > 1)
        cross_plate += plate_conflict
        cross_sample += sample_conflict
        cross_line += line_conflict
        expr_only += !obs
    }
    if (obs) {
        obs_ids++
        duplicate_obs += (obs > 1)
        obs_only += !expr
    }
    if (projected) {
        expr_full += (expr && obs_full)
        expr_minimal += (expr && obs_minimal)
        obs_only_full += (!expr && obs_full)
        obs_only_minimal += (!expr && obs_minimal)
        group_mismatch += (expr && (plate != obs_plate || sample != obs_sample || line != obs_line))
    }
    expr = obs = plate_conflict = sample_conflict = line_conflict = 0
    projected = obs_full = obs_minimal = 0
}
{
    id = "id:" $1
    if (id != last) {
        finish_group()
        last = id
    }
    if (NF == 1 || NF == 5) {
        if (NF == 5) {
            if (!projected) {
                obs_plate = $2
                obs_sample = $3
                obs_line = $4
            }
            projected = 1
            obs_full = obs_full || $5 == "full"
            obs_minimal = obs_minimal || $5 == "minimal"
            full_rows += ($5 == "full")
            minimal_rows += ($5 == "minimal")
            other_rows += ($5 != "full" && $5 != "minimal")
        }
        obs++
        obs_rows++
    } else if (NF == 4) {
        if (!expr) {
            plate = $2
            sample = $3
            line = $4
        }
        plate_conflict = plate_conflict || $2 != plate
        sample_conflict = sample_conflict || $3 != sample
        line_conflict = line_conflict || $4 != line
        expr++
        expr_rows++
    } else {
        exit 1
    }
}
END {
    finish_group()
    printf "%.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f\n",
        expr_rows, expr_ids, duplicate_expr, cross_plate, cross_sample, cross_line,
        obs_rows, obs_ids, duplicate_obs, expr_only, obs_only
    printf "%.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f\n",
        full_rows, minimal_rows, other_rows, expr_full, expr_minimal, obs_only_full, obs_only_minimal, group_mismatch
}
"""


def write_projection(path, columns, stream):
    with pq.ParquetFile(path) as file:
        missing = set(columns) - set(file.schema_arrow.names)
        if missing:
            raise ValueError(f"{path.name} lacks projected fields: {sorted(missing)}")
        rows = 0
        for batch in file.iter_batches(columns=columns, use_threads=False):
            batch = batch.select(columns)
            projected = []
            for name, column in zip(columns, batch.columns, strict=True):
                if pa.types.is_dictionary(column.type):
                    column = column.dictionary_decode()
                if column.null_count or pc.any(pc.equal(column, "")).as_py():
                    raise ValueError(f"Missing cell identity field {name} in {path.name}")
                projected.append(column)
            csv.write_csv(pa.record_batch(projected, names=columns), stream, write_options=TSV)
            rows += batch.num_rows
        if rows != file.metadata.num_rows:
            raise ValueError(f"Row counts do not match the footer of {path.name}")
    return rows


def count_ids(expression, observation, scratch):
    env = dict(os.environ, LC_ALL="C")
    observation_columns = [ID]
    if observation is not None:
        with pq.ParquetFile(observation) as file:
            if set(OBSERVATION_COLUMNS).issubset(file.schema_arrow.names):
                observation_columns = OBSERVATION_COLUMNS
    with TemporaryDirectory(prefix="tahoe-cell-ids-", dir=scratch) as temporary:
        sorted_path = Path(temporary) / "identity.tsv"
        command = [
            "sort", "--parallel=2", "--buffer-size=512M", "--temporary-directory", temporary,
            "--field-separator", "\t", "--key", "1,1", "--output", str(sorted_path),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE, env=env) as sorter:
            with sorter.stdin as stream:
                expression_rows = sum(write_projection(path, EXPRESSION_COLUMNS, stream) for path in expression)
                observation_rows = write_projection(observation, observation_columns, stream) if observation is not None else 0
            if sorter.wait():
                raise subprocess.CalledProcessError(sorter.returncode, command)
        result = subprocess.check_output(["awk", "-F", "\t", COUNT_SORTED_IDS, str(sorted_path)], text=True, env=env)
    counts = dict(zip(COUNTERS + OBSERVATION_COUNTERS, map(int, result.split()), strict=True))
    if counts["expression_rows"] != expression_rows or counts["observation_rows"] != observation_rows:
        raise ValueError("Sorted Tahoe identity rows do not match the Parquet projection")
    if observation is None:
        for key in ("observation_rows", "distinct_observation_ids", "duplicate_observation_ids",
                    "expression_only_ids", "observation_only_ids"):
            counts[key] = None
    if observation_columns == [ID]:
        counts.update(dict.fromkeys(OBSERVATION_COUNTERS))
    elif sum(counts[key] for key in OBSERVATION_COUNTERS[:3]) != observation_rows:
        raise ValueError("Tahoe observation filter counts do not match the Parquet projection")
    return counts


def acquisition_ledger(payload):
    return read(payload / "acquisition-status.json") | read(payload / "acquisition-supplemental.json")


def comparison_status(counts, full_release):
    duplicates = counts["duplicate_expression_ids"] or counts["duplicate_observation_ids"]
    if duplicates or counts["expression_only_ids"] or counts["expression_observation_group_mismatches"]:
        return "differences_found"
    if not full_release:
        return "verified_subset_matched"
    if not counts["observation_only_ids"]:
        return "full_release_matched"
    if (counts["expression_matched_full_filter_ids"] == counts["distinct_expression_ids"] and
            counts["observation_only_minimal_filter_ids"] == counts["observation_only_ids"]):
        return "full_filter_release_matched"
    return "differences_found"


def audit(source, payload, scratch, ledger):
    items = {item["name"]: item for item in source["files"]}
    root = payload / "data/raw/O09"
    expression = [name for name in items if name.startswith("data/")]
    verified = sorted(name for name in expression if available(root / name, items[name], ledger.get(f"O09/{name}", {})))
    if not verified:
        raise ValueError("Expected at least one verified Tahoe expression shard")
    observation = root / OBS_METADATA
    obs_item = items[OBS_METADATA]
    obs_verified = available(observation, obs_item, ledger.get(f"O09/{OBS_METADATA}", {}))
    observation_sha256 = verify(observation, obs_item) if obs_verified else None
    if obs_verified and observation_sha256 is None:
        raise ValueError("Tahoe observation metadata did not match its published checksum")
    counts = count_ids([root / name for name in verified], observation if obs_verified else None, scratch)
    return {
        "source": "O09",
        "source_revision": source["revision"],
        "audited_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "exact cell identifier comparison in locally verified expression and observation Parquet files",
        "identity_key": ID,
        "verified_expression_shards": len(verified),
        "planned_expression_shards": len(expression),
        "verified_observation_metadata": obs_verified,
        "observation_sha256": observation_sha256,
        "identity_comparison": comparison_status(counts, len(verified) == len(expression)) if obs_verified else None,
        "expression_shards": verified,
        **counts,
    }


def publish_audit(manifests, result):
    atomic_json(manifests / RESULT, result)
    print(f"Audited {result['expression_rows']:,} cell rows in {result['verified_expression_shards']} shards", flush=True)


def watch(source, payload, scratch, poll_seconds):
    manifests = payload / "data/manifests"
    expression = {f"O09/{item['name']}" for item in source["files"] if item["name"].startswith("data/")}
    obs_key = f"O09/{OBS_METADATA}"
    obs_pin = next(item["upstream_checksum"] for item in source["files"] if item["name"] == OBS_METADATA)
    with (manifests / ".O09.cell-identity-watch.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            ledger = acquisition_ledger(payload)
            receipts = sum(ledger.get(key, {}).get("status") in VERIFIED for key in expression)
            obs_ready = ledger.get(obs_key, {}).get("status") in VERIFIED
            result_path = manifests / RESULT
            result = read(result_path) if result_path.is_file() else {}
            compared = (result.get("source_revision") == source["revision"] and
                        result.get("verified_observation_metadata") is True and
                        "expression_observation_group_mismatches" in result and
                        f"sha256:{result.get('observation_sha256')}" == obs_pin)
            all_present = receipts == len(expression)

            def report(state):
                atomic_json(manifests / PROGRESS, {
                    "source": "O09", "source_revision": source["revision"], "status": state,
                    "pid": os.getpid(), "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "verified_expression_receipts": receipts, "planned_expression_shards": len(expression),
                    "observation_receipt_ready": obs_ready,
                    "expression_shards_last_compared_to_observations": (
                        result["verified_expression_shards"] if compared else None
                    ),
                    "identity_comparison_last_result": result.get("identity_comparison") if compared else None,
                })

            needs_comparison = not compared or (all_present and result["verified_expression_shards"] != len(expression))
            if obs_ready and needs_comparison:
                report("auditing_full_release" if all_present else "auditing_verified_subset")
                try:
                    result = audit(source, payload, scratch, ledger)
                    publish_audit(manifests, result)
                except Exception:
                    report("failed")
                    raise
                compared = True
            if obs_ready and all_present:
                report("comparison_finished")
                return
            report("waiting_for_expression_shards" if compared else "waiting_for_observation_metadata")
            sleep(poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--watch", action="store_true", help="Compare IDs when observations arrive and again after all expression shards arrive")
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.poll_seconds < 1:
        parser.error("--poll-seconds must be positive")
    payload = args.payload.resolve()
    source = read(args.plan)["sources"]["O09"]
    if args.watch:
        watch(source, payload, args.scratch, args.poll_seconds)
    else:
        result = audit(source, payload, args.scratch, acquisition_ledger(payload))
        publish_audit(payload / "data/manifests", result)


if __name__ == "__main__":
    main()
