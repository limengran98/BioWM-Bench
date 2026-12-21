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


def reference_results(*, task: str | None = None, source: str | None = None,
                      method: str | None = None, archive_v1: bool = False) -> dict:
    """Filter by archive key, preserving the release metadata and the original scores."""
    data = json.loads(files("biowm").joinpath("reference_results_v1.json").read_text(encoding="utf-8"))
    if not archive_v1:
        data["results"] = [paper_record(row) for row in data["results"]]
        for filename in ("measurement_results_v2.json", "timing_results.json"):
            extension = files("biowm").joinpath(filename)
            data["results"].extend(json.loads(extension.read_text(encoding="utf-8")))
        metadata = data["metadata"]
        metadata["catalog_version"] = "2026-12-21"
        metadata["formal_results"] = len(data["results"])
        metadata["task_counts"] = {k: sum(row["task"] == k for row in data["results"])
                                   for k, _ in PAPER_TASKS.values()}
    criteria = {"task": task, "source_id": source, "method_id": method}
    data["results"] = [
        row for row in data["results"]
        if all(value is None or row[key] == value for key, value in criteria.items())
    ]
    data["matching_results"] = len(data["results"])
    return data


def coverage(*, archive_v1: bool = False) -> str:
    """Summarize the released settings, counting each result's primary series once."""
    rows = reference_results(archive_v1=archive_v1)["results"]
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
