"""Read and validate the benchmark catalogs without loading any data or methods."""

from __future__ import annotations

import importlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Mapping

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
if not (DEFAULT_CONFIG_DIR / "protocol.json").is_file():
    DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "configs"
STORAGE_SCOPES = ("benchmark", "optional_processed", "raw_imaging")


@dataclass(frozen=True)
class Registry:
    datasets: Mapping[str, Any]
    methods: Mapping[str, Any]
    protocol: Mapping[str, Any]
    method_runtimes: Mapping[str, Any] | None = None

    @classmethod
    def load(cls, directory: Path = DEFAULT_CONFIG_DIR) -> Registry:
        configs = []
        for name in ("datasets", "methods", "protocol"):
            with (directory / (name + ".json")).open(encoding="utf-8") as stream:
                configs.append(json.load(stream))
        path = directory / "method_runtimes.json"
        runtimes = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        return cls(*configs, method_runtimes=runtimes)

    @property
    def by_source(self):
        return {source["id"]: source for source in self.datasets["sources"]}

    @property
    def by_method(self):
        return {method["id"]: method for method in self.methods["methods"]}

    @property
    def predictors(self):
        entries = (*self.methods["methods"], *self.methods["internal_projects"], *self.methods["references"])
        return {entry["id"]: entry for entry in entries}

    def validate(self) -> None:
        counts = self.protocol["planned_counts"]
        tasks = self.protocol["tasks"]
        sources = self.datasets["sources"]
        methods = self.methods["methods"]
        expected_source_ids = {f"{prefix}{n:02}" for prefix, count in (("S", 15), ("M", 9), ("O", 11))
                               for n in range(1, count + 1)}
        expected_method_ids = {f"B{n:02}" for n in range(1, 16)}

        if len({config["version"] for config in (self.datasets, self.methods, self.protocol)}) != 1:
            raise ValueError("catalog and protocol versions differ")
        if set(self.by_source) != expected_source_ids or len(self.by_source) != len(sources):
            raise ValueError("source IDs do not match the 35 candidates in V2")
        if set(self.by_method) != expected_method_ids or len(self.by_method) != len(methods):
            raise ValueError("method IDs do not match the 15 main candidates in V2")
        if (counts["candidate_sources"], counts["main_methods"], counts["source_method_pairs"]) != (
                len(sources), len(methods), len(sources) * len(methods)):
            raise ValueError("planned counts do not match the full source-method matrix")
        if Counter(source["role"] for source in sources) != counts["roles"]:
            raise ValueError("source role counts differ from V2")
        if Counter(method["tier"] for method in methods) != counts["method_tiers"]:
            raise ValueError("core and extension counts differ from V2")
        if Counter(method["family"] for method in methods if method["tier"] == "core") != counts["core_families"]:
            raise ValueError("core method family counts differ from V2")
        if self.datasets["first_wave"] != ["S01", "S03", "S02", "M01", "M03", "M02", "M07", "O04"]:
            raise ValueError("first wave order differs from V2")
        followup = self.datasets["followup"]
        if len(set(followup)) != len(followup) or set(followup) & set(self.datasets["first_wave"]):
            raise ValueError("follow-up wave overlaps or contains duplicates")
        if set(followup) - self.by_source.keys():
            raise ValueError("follow-up wave contains an unknown source")

        for source in sources:
            sid = source["id"]
            for key in ("reported_scale", "paper_urls", "data_urls", "deduplication", "local_manifest"):
                if not source[key]:
                    raise ValueError(f"{sid}: incomplete source entry ({key})")
            adapter = source["adapter"]
            task_bindings = adapter["tasks"]
            if not task_bindings or not adapter["group_keys_to_audit"]:
                raise ValueError(f"{sid}: missing tasks or grouping keys")
            variants = adapter["variants"]
            if not variants or not all(variants.values()) or {t for selected in variants.values() for t in selected} != set(task_bindings):
                raise ValueError(f"{sid}: variants do not match the source task list")
            for tid, binding in task_bindings.items():
                if tid not in tasks or binding["target"] not in tasks[tid]["target_types"]:
                    raise ValueError(f"{sid}: incompatible task/target ({tid})")
                if tid == "D" and (not binding["modes"] or set(binding["modes"]) - tasks[tid]["modes"].keys()):
                    raise ValueError(f"{sid}: unknown or missing replay mode")
                ready_methods = binding.get("ready_methods")
                if ready_methods is not None and (
                    binding["status"] != "ready" or not ready_methods or len(set(ready_methods)) != len(ready_methods)
                    or any(mid not in self.by_method or
                           self.compatibility(source, self.by_method[mid], tid) not in {"native", "adapted"}
                           for mid in ready_methods)
                ):
                    raise ValueError(f"{sid} {tid}: invalid method readiness list")
            self._validate_size(sid, source["disk_mb"])
            self._validate_storage(sid, source["storage"], source["disk_mb"])
            if adapter["status"] == "ready":
                if not adapter["entrypoint"] or not source["source_version"] or not source["license"]:
                    raise ValueError(f"{sid}: ready adapter requires a plugin, version and license")
                if source["source_review"] != "accepted" or not source["independent_origin_id"]:
                    raise ValueError(f"{sid}: ready source requires accepted audit and independent origin")

        for method in methods:
            mid = method["id"]
            for tid, scope in method["task_support"].items():
                if tid not in tasks or scope not in {"native", "adapted"}:
                    raise ValueError(f"{mid}: invalid task capability {tid} {scope}")
                if set(tasks[tid]["target_types"]).isdisjoint(method["target_types"]):
                    raise ValueError(f"{mid}: no matching target for task {tid}")
            lo, hi = method["estimated_person_days"]
            if not 0 < lo <= hi or set(method["tracks"]) - self.protocol["tracks"].keys():
                raise ValueError(f"{mid}: invalid effort or resource tracks")
            if method["status"] == "reproduced" and not all(
                method[key] for key in ("entrypoint", "revision", "environment_lock")
            ):
                raise ValueError(f"{mid}: reproduced method requires plugin, revision and environment lock")
        self._validate_method_runtimes()

        internal = self.methods["internal_projects"]
        if len(internal) != counts["internal_projects"] or len({m["id"] for m in internal}) != len(internal):
            raise ValueError("internal project count differs from V2")
        for entry in (*internal, *self.methods["references"]):
            if set(entry["tasks"]) - tasks.keys():
                raise ValueError(f"{entry['id']}: unknown task")
        if len(self.predictors) != len(methods) + len(internal) + len(self.methods["references"]):
            raise ValueError("predictor registry contains duplicate IDs")
        if set(self.methods["selection_strategies"]) != self.methods["selector_entrypoints"].keys():
            raise ValueError("replay selector registry differs from the declared strategies")
        metric_ids = set(self.protocol["target_base_metrics"].values())
        for task in tasks.values():
            if "modes" in task:
                for mode in task["modes"].values():
                    metric_ids.update([mode["metric"], *mode["secondary"]])
            else:
                metric_ids.update([task["metric"], *task["secondary"]])
        metric_ids.discard(None)
        if metric_ids != self.protocol["metrics"].keys():
            raise ValueError("metrics registry and task cards differ")

    def _validate_method_runtimes(self):
        if self.method_runtimes is None:
            if any(method.get("runtime_profile") for method in self.by_method.values()):
                raise ValueError("registered method runtimes require method_runtimes.json")
            return
        runtimes = self.method_runtimes
        if runtimes["version"] != self.methods["version"] or runtimes["methods"].keys() != self.by_method.keys():
            raise ValueError("method runtime profiles differ from the registered methods")
        for mid, spec in runtimes["methods"].items():
            method = self.by_method[mid]
            if spec["profile"] not in runtimes["profiles"] or method["runtime_profile"] != spec["profile"]:
                raise ValueError(f"{mid}: inconsistent runtime profile")
            if spec["revision"] != method["revision"] or not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
                raise ValueError(f"{mid}: runtime requires a fixed upstream revision")
            if spec.get("published_asset_track") not in (None, *method["tracks"]):
                raise ValueError(f"{mid}: published weights point to an incompatible resource track")
            if spec["boundary"] == "forecast_window_tensor":
                if not spec["factory"] or any(type(value) is not int or value < 1 for value in spec["settings"].values()):
                    raise ValueError(f"{mid}: malformed tensor architecture setting")
            elif spec["boundary"] != "upstream" or not spec.get("native_entry"):
                raise ValueError(f"{mid}: upstream entrypoint is missing")

    @staticmethod
    def _validate_size(sid, disk):
        lo, hi, evidence = disk["min"], disk["max"], disk["evidence"]
        if not disk["scope"] or evidence not in {"metadata", "reference", "estimate", "reserve", "unknown"}:
            raise ValueError(f"{sid}: missing size scope or evidence")
        if evidence == "unknown":
            if lo is not None or hi is not None:
                raise ValueError(f"{sid}: unknown size must be null")
        elif lo is None or hi is None or not all(isfinite(x) for x in (lo, hi)) or not 0 < lo <= hi:
            raise ValueError(f"{sid}: invalid size range")
        if evidence == "metadata" and not disk["url"]:
            raise ValueError(f"{sid}: missing metadata URL")

    @staticmethod
    def _validate_storage(sid, storage, disk):
        if storage["status"] not in {"verified", "known_subset", "harmonized", "unknown"}:
            raise ValueError(f"{sid}: invalid storage audit status")
        if not storage["source_urls"] or not storage["scope"]:
            raise ValueError(f"{sid}: storage audit needs a scope and evidence URL")
        named_files = set()
        for scope in (*STORAGE_SCOPES, "excluded_assets"):
            for group in storage[scope]:
                size = group["bytes"]
                count = group["file_count"]
                if type(size) is not int or size <= 0 or type(count) is not int or count <= 0:
                    raise ValueError(f"{sid}: positive integer byte and file counts required")
                files = group.get("files")
                if files is None:
                    continue
                if len(files) != count or any(type(x) is not int or x <= 0 for x in files.values()):
                    raise ValueError(f"{sid}: invalid file manifest")
                if sum(files.values()) != size:
                    raise ValueError(f"{sid}: manifest and byte subtotal differ")
                if scope in STORAGE_SCOPES:
                    if named_files.intersection(files):
                        raise ValueError(f"{sid}: file counted in more than one storage scope")
                    named_files.update(files)
        main = storage["benchmark"]
        if bool(main) == (storage["status"] == "unknown"):
            raise ValueError(f"{sid}: known benchmark packages must have a counted size")
        main_mb = sum(group["bytes"] for group in main) / 1_000_000 if main else None
        if disk["min"] != main_mb or disk["max"] != main_mb:
            raise ValueError(f"{sid}: disk_mb differs from the audited benchmark bytes")

    def summary(self):
        sources = list(self.by_source.values())
        methods = list(self.by_method.values())
        ready_origins = {s["independent_origin_id"] for s in sources if s["adapter"]["status"] == "ready"}
        return {
            "version": self.protocol["version"],
            "registered_sources": len(sources),
            "roles": dict(Counter(s["role"] for s in sources)),
            "ready_independent_origins": len(ready_origins),
            "registered_main_methods": len(methods),
            "method_tiers": dict(Counter(m["tier"] for m in methods)),
            "reproduced_main_methods": sum(m["status"] == "reproduced" for m in methods),
            "internal_projects": len(self.methods["internal_projects"]),
            "simple_references": len(self.methods["references"]),
            "selection_strategies": len(self.methods["selection_strategies"]),
            "update_strategies": len(self.methods["update_strategies"]),
            "reviews": dict(Counter(s["source_review"] for s in sources)),
            "task_candidates": dict(Counter(tid for s in sources for tid in s["adapter"]["tasks"])),
            "size_evidence": dict(Counter(s["disk_mb"]["evidence"] for s in sources)),
            "first_wave": self.datasets["first_wave"],
            "planned_counts": self.protocol["planned_counts"],
        }

    def storage_summary(self):
        by_source = {}
        totals = Counter()
        counts = Counter()
        for source in self.datasets["sources"]:
            storage = source["storage"]
            sizes = {
                scope: sum(group["bytes"] for group in storage[scope])
                for scope in STORAGE_SCOPES
            }
            totals.update(sizes)
            status = storage["status"]
            counts[status] += 1
            if status == "unknown":
                sizes["benchmark"] = None
            by_source[source["id"]] = {"status": status, **sizes}
        processed = totals["benchmark"] + totals["optional_processed"]
        first_wave = {sid: by_source[sid]["benchmark"] for sid in self.datasets["first_wave"]}
        return {
            **self.datasets["storage_audit"],
            "registered_sources": len(by_source),
            "status_counts": dict(counts),
            "first_wave_bytes": sum(size for size in first_wave.values() if size is not None),
            "first_wave_unknown_sources": [sid for sid, size in first_wave.items() if size is None],
            "known_benchmark_bytes": totals["benchmark"],
            "known_optional_processed_bytes": totals["optional_processed"],
            "known_benchmark_with_optional_processed_bytes": processed,
            "known_listed_raw_imaging_bytes": totals["raw_imaging"],
            "known_benchmark_with_optional_processed_and_listed_raw_imaging_bytes": processed + totals["raw_imaging"],
            "unknown_benchmark_sources": [sid for sid, row in by_source.items() if row["benchmark"] is None],
            "by_source": by_source,
        }

    def compatibility(self, source, method, task_id):
        """Return prospective scope for a registered source/method/task triple."""
        binding = source["adapter"]["tasks"][task_id]
        target = binding["target"]
        configured_scope = method["task_support"].get(task_id)
        if method["intervention_scope"] == "genetic" and source["adapter"]["intervention_scope"] != "genetic":
            return "not_applicable"
        if task_id == "D" and target in method["target_types"]:
            return "selector_separate"
        if not configured_scope or target not in method["target_types"]:
            return "not_applicable"
        if task_id == "A2" and (source["adapter"]["genetic_conditioned_time"] or
                               binding.get("measurement") == "reporter_fluorescence"):
            return "adapted"
        return configured_scope

    def matrix(self, *, source_id=None, task=None):
        sources = self.by_source
        selected = [sources[source_id]] if source_id else sources.values()
        for source in selected:
            for task_id, binding in source["adapter"]["tasks"].items():
                if task and task_id != task:
                    continue
                for method in self.methods["methods"]:
                    source_status = binding["status"]
                    if "ready_methods" in binding and method["id"] not in binding["ready_methods"]:
                        source_status = "pending_source_audit"
                    yield {
                        "source_id": source["id"], "task": task_id, "target": binding["target"],
                        "method_id": method["id"], "scope": self.compatibility(source, method, task_id),
                        "source_status": source_status, "method_status": method["status"],
                    }

    def dataset_adapter(self, source_id: str):
        adapter = self.by_source[source_id]["adapter"]
        return _load_factory(source_id, adapter.get("entrypoint"))

    def predictor(self, method_id: str):
        method = self.predictors[method_id]
        return _load_factory(method_id, method.get("entrypoint"))

    def initialize_trajectory(self, method_id: str, *, observations: int, actions: int, outputs: int):
        if self.method_runtimes is None:
            raise LookupError("no method runtime profiles are configured")
        spec = self.method_runtimes["methods"][method_id]
        if spec["boundary"] != "forecast_window_tensor":
            raise LookupError(f"{method_id}: use the registered upstream runtime")
        factory = _resolve_factory(method_id, spec["factory"])
        return factory(method_id, observations=observations, actions=actions, outputs=outputs,
                       settings=spec["settings"])

    def selector(self, strategy: str):
        return _load_factory(strategy, self.methods["selector_entrypoints"][strategy])


def _load_factory(component_id, entrypoint):
    """Explicitly load a local adapter or predictor factory when it is connected."""
    return _resolve_factory(component_id, entrypoint)()


def _resolve_factory(component_id, entrypoint):
    if not entrypoint:
        raise LookupError(f"{component_id}: interface registered; local implementation pending")
    module, separator, name = entrypoint.partition(":")
    if not separator or not module or not name:
        raise ValueError(f"{component_id}: entrypoint must use module:factory syntax")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise TypeError(f"{component_id}: entrypoint must be callable")
    return factory
