"""Freeze and materialize the measured Tahoe known-condition B candidate folds."""

import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import heapq
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from acquire_share import atomic_json
from audit_tahoe_metadata import read


CELL_ID = "BARCODE_SUB_LIB_ID"
CELLS = 32
FEATURES = 128
GROUPS = 16
VARIANT = "known_condition_plate_pilot_v1"
ALL_ELIGIBLE_VARIANT = "known_condition_plate_all_eligible_v1"


def order(value):
    return sha256(f"{VARIANT}:{value}".encode()).digest()


def plate_groups(membership):
    by_plate, vehicles = {}, {}
    for plate, rows in membership["samples_by_plate"].items():
        controls = sorted((row for row in rows if row["vehicle"]), key=lambda row: row["sample"])
        if len(controls) != 2:
            raise ValueError(f"Expected two vehicle samples on {plate}")
        vehicles[plate] = controls
        eligible = {}
        for row in sorted(rows, key=lambda row: row["sample"]):
            if row["vehicle"]:
                continue
            condition = tuple(tuple(entry) for entry in row["dose_condition"])
            for line, count in row["full_quality_cells_by_cell_line"].items():
                if count >= CELLS and all(v["full_quality_cells_by_cell_line"].get(line, 0) >= CELLS // 2 for v in controls):
                    eligible.setdefault((condition, line), row["sample"])
        by_plate[plate] = eligible
    return by_plate, vehicles


def plan_folds(frozen, membership, *, all_eligible=False):
    by_plate, vehicles = plate_groups(membership)

    coverage, choices = {}, []
    for query, fold in frozen["folds"].items():
        options = []
        for support in fold["train_plates"]:
            fit = [plate for plate in fold["train_plates"] if plate != support]
            keys = by_plate[query].keys() & by_plate[support].keys()
            groups = {key: [plate for plate in fit if key in by_plate[plate]] for key in keys}
            groups = {key: plates for key, plates in groups.items() if plates}
            options.append((support, groups))
        support, groups = min(options, key=lambda option: (-len(option[1]), order(option[0])))
        coverage[query] = {"support_plate": support, "eligible_groups": len(groups)}
        choices.append((query, support, groups))

    folds = {}
    for query, support, groups in choices:
        if len(groups) < GROUPS:
            continue
        condition_counts, rank = Counter(), {}
        for key in sorted(groups, key=order):
            rank[key] = condition_counts[key[0]]
            condition_counts[key[0]] += 1
        selected = sorted(groups, key=lambda key: (rank[key], order(key)))
        if not all_eligible:
            selected = selected[:GROUPS]
        rows = []
        for key in selected:
            condition, line = key
            fit = min(groups[key], key=order)
            rows.append({"condition": condition, "cell_line": line, "fit_plate": fit,
                         "fit": by_plate[fit][key], "support": by_plate[support][key], "query": by_plate[query][key],
                         "support_controls": [row["sample"] for row in vehicles[support]],
                         "query_controls": [row["sample"] for row in vehicles[query]]})
        folds[query] = {"query_plate": query, "support_plate": support, "coverage_by_query_plate": coverage, "groups": rows}
    return folds


def pilot_fold(folds):
    if not folds:
        raise ValueError("No Tahoe query plate has enough independent measured groups")
    plate = min(folds, key=lambda name: (-folds[name]["coverage_by_query_plate"][name]["eligible_groups"], order(name)))
    return folds[plate]


def required_counts(groups):
    required = {}
    for group in groups:
        line = group["cell_line"]
        for role in ("fit", "support", "query"):
            required[group[role], line] = CELLS
        for role in ("support_controls", "query_controls"):
            for sample in group[role]:
                required[sample, line] = CELLS // 2
    return required


def select_cells(root, shard_names, required):
    samples = sorted({sample for sample, _ in required})
    reservoirs = defaultdict(list)
    for i, name in enumerate(shard_names, 1):
        path = root / name
        with pq.ParquetFile(path) as file:
            sample_column = file.schema.names.index("sample")
            for row_group in range(file.metadata.num_row_groups):
                span = file.metadata.row_group(row_group).column(sample_column).statistics
                if span and span.has_min_max and not any(span.min <= sample <= span.max for sample in samples):
                    continue
                columns = ("sample", "cell_line_id", CELL_ID)
                keys = file.read_row_group(row_group, columns=list(columns), use_threads=False)
                values = (keys[column].to_pylist() for column in columns)
                for row, (sample, line, cell) in enumerate(zip(*values, strict=True)):
                    group = sample, line
                    if group not in required:
                        continue
                    heap = reservoirs[group]
                    entry = (-int.from_bytes(order(cell), "big"), cell, name, row_group, row)
                    if len(heap) < required[group]:
                        heapq.heappush(heap, entry)
                    elif entry > heap[0]:
                        heapq.heapreplace(heap, entry)
        if i % 400 == 0:
            print(f"Inspected {i:,}/{len(shard_names):,} Tahoe shard headers", flush=True)
    if any(len(reservoirs[group]) != count for group, count in required.items()):
        raise ValueError("Measured Tahoe cohort differs from the frozen cell counts")
    selected = {key: sorted(values, reverse=True) for key, values in reservoirs.items()}
    cells = [entry[1] for values in selected.values() for entry in values]
    if len(set(cells)) != len(cells):
        raise ValueError("Repeated Tahoe cells across sampled source groups")
    return selected


def read_expression(root, selected, gene_tokens):
    locations = defaultdict(list)
    for values in selected.values():
        for _, cell, name, row_group, row in values:
            locations[name, row_group].append((cell, row))

    expression = {}
    for (name, row_group), entries in sorted(locations.items()):
        with pq.ParquetFile(root / name) as file:
            block = file.read_row_group(row_group, columns=[CELL_ID, "genes", "expressions"], use_threads=False)
        for cell, row in entries:
            if block[CELL_ID][row].as_py() != cell:
                raise ValueError("Tahoe sampled expression cell does not match its identifier")
            tokens = np.asarray(block["genes"][row].as_py(), dtype=np.int64)
            counts = np.asarray(block["expressions"][row].as_py(), dtype=np.float64)
            special = (tokens == 1) & (counts == -2)
            tokens, counts = tokens[~special], counts[~special]
            if (not set(tokens).issubset(gene_tokens) or len(set(tokens)) != len(tokens) or
                    not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any()):
                raise ValueError("Tahoe count data do not agree with the pinned gene vocabulary")
            total = counts.sum()
            if total <= 0:
                raise ValueError("Empty Tahoe cell expression profile")
            expression[cell] = tokens, np.log1p(counts * (10_000 / total))
    return expression


def encode_cohorts(fit, selected, expression):
    seen = Counter()
    for key in fit:
        for _, cell, *_ in selected[key]:
            tokens, values = expression[cell]
            seen.update(map(int, tokens[values > 0]))
    panel = sorted(seen, key=lambda token: (-seen[token], token))[:FEATURES]
    if len(panel) != FEATURES:
        raise ValueError("The Tahoe fit partition has too few observed genes")
    return panel, project_cohorts(panel, selected, expression)


def project_cohorts(panel, selected, expression):
    index = {token: i for i, token in enumerate(panel)}

    profiles = {}
    for key, cells in selected.items():
        matrix = np.zeros((len(cells), len(panel)), dtype=np.float64)
        for row, (_, cell, *_) in enumerate(cells):
            tokens, values = expression[cell]
            for token, value in zip(tokens, values, strict=True):
                if token in index:
                    matrix[row, index[token]] = value
        profiles[key] = matrix
    return profiles


def encode_inputs(groups, selected, expression, *, panel=None):
    if panel is None:
        fit = {(group["fit"], group["cell_line"]) for group in groups}
        panel, profiles = encode_cohorts(fit, selected, expression)
    else:
        profiles = project_cohorts(panel, selected, expression)
    matrices = {}
    for i, group in enumerate(groups):
        line = group["cell_line"]
        for role in ("fit", "support", "query"):
            matrices[f"{i}_{role}"] = profiles[group[role], line]
        for role in ("support_controls", "query_controls"):
            matrices[f"{i}_{role}"] = np.concatenate([profiles[sample, line] for sample in group[role]])
    return panel, matrices


def write_inputs(output, fold, selected, expression, frozen, frozen_hash, *, parent=None):
    groups = fold["groups"]
    metadata = {}
    feature_selection = "Most frequent positive counts in fit cells, ties by token ID"
    if parent is None:
        variant = VARIANT
        panel, matrices = encode_inputs(groups, selected, expression)
    else:
        original, original_path = parent
        variant = ALL_ELIGIBLE_VARIANT
        panel, matrices = encode_inputs(groups, selected, expression, panel=original["genes"])
        with np.load(original_path / "inputs.npz", allow_pickle=False) as known:
            if any(not np.array_equal(known[key], matrices[key]) for key in known.files):
                raise ValueError(f"Expanded Tahoe inputs changed an original cohort or feature on {fold['query_plate']}")
        for row in original["selected_cells"]:
            key = row["sample"], row["cell_line"]
            if row["cells"] != [cell[1] for cell in selected[key]]:
                raise ValueError(f"Expanded Tahoe inputs changed a sampled pilot cell on {fold['query_plate']}")
        metadata = {"parent_run_spec_sha256": sha256((original_path / "run-spec.json").read_bytes()).hexdigest(),
                    "parent_groups": len(original["groups"])}
        feature_selection = "Reuse the fit-only genes from the verified 16-group query-plate pilot"
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "inputs.tmp.npz"
    np.savez_compressed(temp, **matrices)
    temp.replace(output / "inputs.npz")
    atomic_json(output / "run-spec.json", {"source": "O09", "task": "B", "variant": variant,
                "release_revision": frozen["source_revision"], "frozen_membership_sha256": frozen_hash,
                "input_sha256": sha256((output / "inputs.npz").read_bytes()).hexdigest(),
                "cells_per_treatment": CELLS, "cells_per_control_sample": CELLS // 2, "budgets": [0, 1],
                "genes": panel, "feature_selection": feature_selection, **metadata,
                "measurement": "log1p(count / all verified gene counts in cell * 10000)", **fold,
                "selected_cells": [{"sample": sample, "cell_line": line, "cells": [row[1] for row in values]}
                                   for (sample, line), values in sorted(selected.items())]})
    print(f"Prepared {len(groups)} Tahoe B groups on {fold['query_plate']} with {fold['support_plate']} support", flush=True)


def load_membership(payload):
    manifests = payload / "data/manifests"
    frozen_path = manifests / "O09.frozen-plate-membership.json"
    frozen = read(frozen_path)
    reference = frozen["evidence"]["membership"]
    membership_path = manifests / reference["file"]
    if sha256(membership_path.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError("Tahoe membership differs from the frozen split")
    if frozen["source"] != "O09" or frozen["status"] != "plate_membership_frozen":
        raise ValueError("Expected the full-release Tahoe plate membership receipt")
    return frozen, sha256(frozen_path.read_bytes()).hexdigest(), read(membership_path)


def expression_release(payload, frozen):
    root = payload / "data/raw/O09"
    acquisition = frozen["evidence"]["acquisition"]
    acquisition_path = payload / "data/manifests" / acquisition["file"]
    if sha256(acquisition_path.read_bytes()).hexdigest() != acquisition["sha256"]:
        raise ValueError("Tahoe acquisition differs from the frozen release")
    receipt = read(acquisition_path)
    shards = sorted(row["file"] for row in receipt["files"] if row["file"].startswith("data/"))
    if len(shards) != frozen["expression_shards"]:
        raise ValueError("Tahoe acquisition differs from the frozen release")
    return root, shards


def original_cohorts(payload, frozen_hash, folds):
    base = payload / "pilot-runs/O09/b-known-condition-plate-folds-v1"
    proof = read(base / "verification.json")
    if ((proof["source"], proof["task"], proof["variant"], proof["status"]) != ("O09", "B", VARIANT, "h100_plate_replays_verified")
            or proof["frozen_membership_sha256"] != frozen_hash or set(folds) != set(proof["folds"])):
        raise ValueError("Expanded Tahoe B needs all verified parent query plates")
    parents = {}
    for plate, fold in folds.items():
        root = base / "folds" / plate / "inputs"
        path = root / "run-spec.json"
        spec = read(path)
        if (sha256(path.read_bytes()).hexdigest() != proof["folds"][plate]["frozen_run_spec_sha256"]
                or sha256((root / "inputs.npz").read_bytes()).hexdigest() != spec["input_sha256"]
                or spec["query_plate"] != plate or spec["support_plate"] != fold["support_plate"]
                or len(spec["groups"]) != GROUPS or len(spec["genes"]) != FEATURES
                or spec["groups"] != json.loads(json.dumps(fold["groups"][:GROUPS]))):
            raise ValueError(f"Expanded Tahoe B changes the parent query cohort on {plate}")
        parents[plate] = (spec, root)
    return parents


def prepare(payload, output, all_folds=False, *, all_eligible=False):
    frozen, frozen_hash, membership = load_membership(payload)
    folds = plan_folds(frozen, membership, all_eligible=all_eligible)
    variant = ALL_ELIGIBLE_VARIANT if all_eligible else VARIANT
    if all_folds:
        if set(folds) != set(frozen["folds"]):
            raise ValueError("At least one frozen query plate lacks sufficient measured groups")
        destinations = {plate: output / "folds" / plate / "inputs" for plate in folds}
    else:
        fold = pilot_fold(folds)
        folds = {fold["query_plate"]: fold}
        destinations = {fold["query_plate"]: output}
    parents = original_cohorts(payload, frozen_hash, folds) if all_eligible else {}

    pending = {}
    for plate, path in destinations.items():
        spec_path = path / "run-spec.json"
        if not spec_path.exists():
            pending[plate] = required_counts(folds[plate]["groups"])
            continue
        spec = read(spec_path)
        expected_fold = json.loads(json.dumps(folds[plate]))
        if (spec["variant"] != variant or spec["frozen_membership_sha256"] != frozen_hash or
                spec["input_sha256"] != sha256((path / "inputs.npz").read_bytes()).hexdigest() or
                any(spec[key] != value for key, value in expected_fold.items())):
            raise ValueError(f"Saved Tahoe inputs do not match the frozen plan for {plate}")
        if all_eligible:
            parent, parent_path = parents[plate]
            if (spec["parent_run_spec_sha256"] != sha256((parent_path / "run-spec.json").read_bytes()).hexdigest()
                    or spec["genes"] != parent["genes"]):
                raise ValueError(f"Saved expanded Tahoe features differ from the parent on {plate}")
    root, shards = expression_release(payload, frozen)
    if pending:
        required = {}
        for counts in pending.values():
            for group, n in counts.items():
                if required.setdefault(group, n) != n:
                    raise ValueError("A Tahoe source group has conflicting frozen sample sizes")
        selected = select_cells(root, shards, required)
        vocab = set(pq.read_table(root / "metadata/gene_metadata.parquet", columns=["token_id"])[0].to_pylist())
        expression = read_expression(root, selected, vocab)
        for plate, counts in pending.items():
            cells = {key: selected[key] for key in counts}
            write_inputs(destinations[plate], folds[plate], cells, expression, frozen, frozen_hash, parent=parents.get(plate))
    if all_folds:
        atomic_json(output / "batch-spec.json", {"source": "O09", "task": "B", "variant": variant,
                    "frozen_membership_sha256": frozen_hash,
                    "folds": {plate: sha256((path / "run-spec.json").read_bytes()).hexdigest()
                              for plate, path in destinations.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-folds", action="store_true", help="Prepare and record every frozen query plate")
    parser.add_argument("--all-eligible-groups", action="store_true", help="Expand each verified query fold to all matched groups")
    args = parser.parse_args()
    if args.all_eligible_groups and not args.all_folds:
        parser.error("Expansion requires --all-folds")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.output / "run-spec.json").exists():
            parser.error("Use a new candidate directory or score the existing frozen inputs")
        prepare(args.payload.resolve(), args.output.resolve(), args.all_folds, all_eligible=args.all_eligible_groups)


if __name__ == "__main__":
    main()
