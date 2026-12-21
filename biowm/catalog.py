"""Read the frozen reference scores without importing model or data dependencies."""

from __future__ import annotations

from importlib.resources import files
import json


# B, C and D have different meanings in the paper and in the original files.
# Never infer the naming scheme from the user's task string.
PAPER_TASKS = {
    "A": ("A1", "Single-cell trajectories"),
    "B": ("A2", "Population distributions"),
    "C": ("A3", "Terminal protein levels"),
    "D": ("A4", "Forecast revision"),
    "E": ("B", "Transfer across conditions"),
    "F": ("C", "Feedback correction"),
    "G": ("D", "Measurement selection"),
    "H": ("H", "Measurement timing"),
}


def paper_record(record: dict) -> dict:
    """Select the population scores once, before any filtering or aggregation."""
    if record["task"] != PAPER_TASKS["B"][0]:
        return record
    origin = "共同起点"
    return {
        **record,
        "setting": "从最近一次实测分布预测未来群体分布",
        "primary_series": origin,
        "series": {origin: record["series"][origin]},
    }


def evaluated_methods() -> dict:
    """Names and IDs used by the score archive, separate from the V2 planning registry."""
    from .registry import DEFAULT_CONFIG_DIR
    return json.loads((DEFAULT_CONFIG_DIR / "evaluated_methods.json").read_text(encoding="utf-8"))


def method_coverage() -> dict:
    """Return the evaluated task letters, source IDs and setting count for each method."""
    records = reference_results()["results"]
    by_method = {}
    for mid, names in evaluated_methods().items():
        rows = [r for r in records if r["method_id"] == mid]
        by_method[mid] = {
            **names,
            "paper_tasks": [t for t, (key, _) in PAPER_TASKS.items() if any(r["task"] == key for r in rows)],
            "source_ids": sorted({r["source_id"] for r in rows}),
            "settings": len(rows),
        }
    return by_method


def reference_results(*, task: str | None = None, source: str | None = None,
                      method: str | None = None, archive_v1: bool = False,
                      archive_v2: bool = False, groups: bool = False) -> dict:
    """Filter current records or request either historical snapshot unchanged."""
    if archive_v1 and archive_v2:
        raise ValueError("select at most one archive")
    if groups and (archive_v1 or archive_v2):
        raise ValueError("paired groups describe the current catalog only")
    data = json.loads(files("biowm").joinpath("reference_results_v1.json").read_text(encoding="utf-8"))
    if not archive_v1:
        records = [paper_record(row) for row in data["results"]]
        data["results"] = records
        extras = ["measurement_results_v2.json", "timing_results.json"]
        if not archive_v2:
            extras.append("expanded_results.json")
        for filename in extras:
            extension = files("biowm").joinpath(filename)
            records.extend(json.loads(extension.read_text(encoding="utf-8")))
        metadata = data["metadata"]
        metadata["catalog_version"] = "2026-12-21" if archive_v2 else "0.6.0"
        metadata["formal_results"] = len(records)
        metadata["task_counts"] = {k: sum(row["task"] == k for row in records)
                                   for k, _ in PAPER_TASKS.values()}
        if not archive_v2:
            metadata["sources"] = len({r["source_id"] for r in records})
            metadata["methods"] = len({r["method_id"] for r in records})
            metadata["source_method_pairs"] = len({(r["source_id"], r["method_id"]) for r in records})
            metadata["task_source_pairs"] = len({(r["task"], r["source_id"]) for r in records})
            metadata["paired_groups"] = sum(r["series"][r["primary_series"]]["test_groups"] for r in records)
    if method is not None:
        aliases = {name.casefold(): mid for mid, names in evaluated_methods().items()
                   for name in (mid, names["name"], names["score_name"])}
        method = aliases.get(method.casefold(), method)
    criteria = {"task": task, "source_id": source, "method_id": method}
    data["results"] = [
        row for row in data["results"]
        if all(value is None or row[key] == value for key, value in criteria.items())
    ]
    if groups:
        paired = json.loads(files("biowm").joinpath("paired_groups.json").read_text(encoding="utf-8"))
        for row in data["results"]:
            row["comparison"] = paired[row["result_id"]]
    data["matching_results"] = len(data["results"])
    return data


def coverage(*, archive_v1: bool = False, archive_v2: bool = False) -> str:
    """Summarize the released settings, counting each result's primary series once."""
    rows = reference_results(archive_v1=archive_v1, archive_v2=archive_v2)["results"]
    table = [f"{'Paper':<7}{'Key':<6}{'Task':<30}{'Sources':>8}{'Methods':>9}{'Settings':>10}{'Groups':>8}"]

    def line(letter, key, name, records):
        sources = len({r["source_id"] for r in records})
        methods = len({r["method_id"] for r in records})
        groups = sum(r["series"][r["primary_series"]]["test_groups"] for r in records)
        return f"{letter:<7}{key:<6}{name:<30}{sources:>8}{methods:>9}{len(records):>10}{groups:>8}"

    for letter, (key, name) in PAPER_TASKS.items():
        records = [r for r in rows if r["task"] == key]
        if records:
            table.append(line(letter, key, name, records))
    table.append(line("", "", "Total", rows))
    return "\n".join(table)
