"""Publish acquisition coverage and verified run evidence for the benchmark registry."""

import argparse
from collections import Counter, OrderedDict, defaultdict
import csv
import json
from pathlib import Path

from .acp_coordination import remote_allocation
from .registry import Registry


def read_document(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit_csv(path, rows):
    rows = list(rows)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def equal_checkpoint(left, right):
    import torch

    def equal(a, b):
        if type(a) is not type(b):
            # A fitted PyTorch state dict may be saved directly or repacked before scoring.
            if {type(a), type(b)} != {dict, OrderedDict}:
                return False
            if not a or not b or not all(isinstance(value, torch.Tensor) for state in (a, b) for value in state.values()):
                return False
        if isinstance(a, torch.Tensor):
            return a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(value, b[key]) for key, value in a.items())
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return a == b

    return equal(torch.load(left, map_location="cpu", weights_only=True),
                 torch.load(right, map_location="cpu", weights_only=True))


def same_json(left, right):
    if not right.is_file():
        return False
    a, b = read_document(left), read_document(right)
    for row in (a, b):
        for name in ("wall_seconds", "checkpoint"):
            row.pop(name, None)
    return a == b


def methods_in(summary):
    if "methods" in summary:
        return set(summary["methods"])
    return set.union(*(set(fold) for fold in summary["folds"].values()))


def fold_ids(paths, suffix):
    return {path.name.split("fold-", 1)[1].removesuffix(suffix) for path in paths}


def records(runs, registry):
    references = {ref["id"] for ref in registry.methods["references"]}
    known = registry.by_method.keys() | references
    evidence = defaultdict(list)
    for path in sorted(runs.glob("*/*/**/summary.json")):
        folder = path.parent
        if any(part.endswith("-replay") for part in folder.relative_to(runs).parts):
            continue
        summary = read_document(path)
        source, task = summary.get("source"), summary.get("task")
        if source not in registry.by_source or task not in registry.by_source[source]["adapter"]["tasks"]:
            continue
        replay = folder.with_name(folder.name + "-replay")
        freeze = folder / "run-spec.json"
        if not freeze.is_file():
            freeze = folder.parent / "run-spec.json"
        if not freeze.is_file():
            continue
        fixed = freeze if freeze.parent != folder else replay / freeze.name
        paired = same_json(path, replay / path.name) and same_json(freeze, fixed)
        paired = paired and all(same_json(p, replay / p.name) for p in folder.glob("fold-*.json")
                                if not p.name.endswith(".metrics.json"))
        for spec in ("fit-spec.json", "runtime-lock.json"):
            original_spec = folder / spec
            if original_spec.is_file():
                paired = paired and same_json(original_spec, replay / spec)
        runtime = folder / "runtime-lock.json"
        if not runtime.is_file() and paired and (replay / runtime.name).is_file():
            runtime = replay / runtime.name
        for method in sorted(methods_in(summary) & known):
            metrics = sorted(folder.glob(f"{method}.fold-*.metrics.json"))
            if not metrics:
                if summary.get("method") is not None and method in references:
                    metrics = sorted(folder.glob(f"{summary['method']}.fold-*.metrics.json"))
                else:
                    metrics = sorted(folder.glob("fold-*.metrics.json"))
            measured_folds = fold_ids(metrics, ".metrics.json")
            if not measured_folds or ("folds" in summary and measured_folds != set(summary["folds"])):
                continue
            checkpoints = sorted(folder.glob(f"{method}.fold-*.pt"))
            if method in registry.by_method and fold_ids(checkpoints, ".pt") != measured_folds:
                continue
            repeated = paired and all(same_json(p, replay / p.name) for p in metrics)
            repeated = repeated and all((replay / p.name).is_file() and equal_checkpoint(p, replay / p.name)
                                        for p in checkpoints)
            evidence[source, task, method].append({
                "variant": summary.get("variant", freeze.parent.name), "run": str(folder.relative_to(runs)),
                "replay": str(replay.relative_to(runs)) if repeated else None, "folds": len(metrics),
                "frozen_protocol": str(freeze.relative_to(runs)),
                "runtime_lock": str(runtime.relative_to(runs)) if runtime.is_file() else None,
                "metrics": [str(p.relative_to(runs)) for p in metrics],
                "checkpoints": [str(p.relative_to(runs)) for p in checkpoints]})
    return evidence


def incompatibility_reason(tasks, source, method):
    matching_targets = [row for row in tasks if row["target"] in method["target_types"]]
    if not matching_targets:
        return "target_type_mismatch"
    needs_genetic = method["intervention_scope"] == "genetic" and source["adapter"]["intervention_scope"] != "genetic"
    if not any(row["task"] in method["task_support"] for row in matching_targets):
        return "task_adapter_and_genetic_perturbation_required" if needs_genetic else "task_adapter_missing"
    if needs_genetic:
        return "genetic_perturbation_required"
    return "task_binding_unavailable"


def source_method_rows(matrix, registry, manifests):
    sources = registry.by_source
    methods = registry.by_method
    grouped = defaultdict(list)
    for row in matrix:
        grouped[row["source_id"], row["method_id"]].append(row)
    for (source_id, method_id), tasks in grouped.items():
        source = sources[source_id]
        manifest = manifests[source_id]
        archive = manifest["acquisition_status"]
        coverage = source["storage"]["status"]
        eligible = [task for task in tasks if task["scope"] in {"native", "adapted"}]
        ready = [task["task"] for task in eligible if task["source_status"] == "ready"]
        replayed = [task["task"] for task in eligible if task["execution_status"] == "replayed"]
        if replayed:
            status = "completed"
        elif not eligible:
            status = "incompatible"
        elif any(task["execution_status"] == "scored" for task in eligible):
            status = "replay_pending"
        elif archive != "acquired":
            status = "download_blocked"
        elif ready:
            status = "ready_task_pending_run"
        elif coverage == "known_subset":
            status = "subset_audit_pending"
        else:
            status = "source_audit_pending"
        yield {"source_id": source_id, "method_id": method_id, "status": status,
               "incompatibility_reason": incompatibility_reason(tasks, source, methods[method_id]) if not eligible else "",
               "eligible_tasks": ",".join(task["task"] for task in eligible), "ready_tasks": ",".join(ready),
               "replayed_tasks": ",".join(replayed), "archive_status": archive, "archive_coverage": coverage,
               "verified_files": manifest["verified_files"], "planned_files": manifest["planned_files"]}


def publish(payload, output):
    registry = Registry.load()
    registry.validate()
    manifests = payload / "data" / "manifests"
    by_source = {sid: read_document(manifests / f"{sid}.json") for sid in registry.by_source}
    evidence = records(payload / "runs", registry)

    def attach(binding):
        source = by_source[binding["source_id"]]
        key = binding["source_id"], binding["task"], binding["method_id"]
        runs = evidence.get(key, ())
        status = "replayed" if any(r["replay"] for r in runs) else "scored" if runs else "pending"
        if binding["scope"] == "not_applicable":
            status = "not_applicable"
        return {**binding, "archive_status": source["acquisition_status"], "execution_status": status,
                "run_evidence": json.dumps(runs, ensure_ascii=False)}

    matrix = [attach(row) for row in registry.matrix()]
    source_methods = list(source_method_rows(matrix, registry, by_source))
    refs = []
    for sid, source in registry.by_source.items():
        for task, binding in source["adapter"]["tasks"].items():
            for ref in registry.methods["references"]:
                refs.append(attach({"source_id": sid, "task": task, "target": binding["target"], "method_id": ref["id"],
                                    "scope": "reference" if task in ref["tasks"] else "not_applicable",
                                    "source_status": binding["status"], "method_status": ref["status"]}))
    candidates = []
    for sid, source in by_source.items():
        supported = [row for row in matrix if row["source_id"] == sid and row["execution_status"] == "replayed"]
        candidates.append({"source_id": sid, "study": registry.by_source[sid]["study_name"],
                           "archive_status": source["acquisition_status"], "planned_bytes": source["planned_bytes"],
                           "verified_bytes": source["verified_bytes"], "partial_bytes": source["partial_bytes"],
                           "verified_files": source["verified_files"], "planned_files": source["planned_files"],
                           "acquisition_scope": source["scope"], "formal_acceptance": registry.by_source[sid]["source_review"],
                           "tasks_with_replayed_methods": ",".join(sorted({row["task"] for row in supported}))})

    output.mkdir(exist_ok=True, parents=True)
    emit_csv(output / "data-task-method.csv", matrix)
    emit_csv(output / "source-method-progress.csv", source_methods)
    emit_csv(output / "simple-references.csv", refs)
    emit_csv(output / "candidate-source-coverage.csv", candidates)
    replayed = {row["method_id"] for row in matrix if row["execution_status"] == "replayed"}
    print(f"{len(candidates)} candidate sources, {len(matrix)} method bindings, "
          f"{len(refs)} reference bindings, {len(replayed)} replayed formal methods")
    counts = Counter(row["status"] for row in source_methods)
    print(f"{counts['completed']}/{len(source_methods)} source-method pairs completed")
    print(", ".join(f"{status}={count}" for status, count in sorted(counts.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    if args.output.resolve() == payload / "runs/index" and remote_allocation(payload.parent):
        print("Shared evidence publication is assigned to the active ACP node")
        return 75
    publish(args.payload, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
