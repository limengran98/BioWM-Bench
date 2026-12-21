"""Compare persistence with the same verified A1 methods at every measured source."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from biowm.registry import Registry
from scripts.compare_verified_persistence import SUMMARY_FIELDS, comparison_rows, summarize_comparisons


def summarize(runs, index, catalog):
    by_source = defaultdict(dict)
    paired = (row for row in comparison_rows(runs, index) if row[0] == "A1")
    for row in summarize_comparisons(paired):
        record = dict(zip(SUMMARY_FIELDS, row, strict=True))
        source, method = record["source_id"], record["method_id"]
        if method in by_source[source] or record["persistence_mean"] <= 0:
            raise ValueError(f"Expected one replayed comparison with positive persistence error for {source} {method}")
        by_source[source][method] = record

    origins = {source: catalog[source]["independent_origin_id"] for source in by_source}
    if len(origins) < 2 or not all(origins.values()) or len(set(origins.values())) != len(origins):
        raise ValueError("A1 equal-source aggregation requires distinct recorded origins")
    common = sorted(set.intersection(*(set(methods) for methods in by_source.values())))
    if not common:
        raise ValueError("The verified A1 sources have no methods in common")

    sources = {}
    for source, methods in sorted(by_source.items()):
        comparable = {method: {**methods[method],
                               "model_to_persistence_ratio": methods[method]["method_mean"] / methods[method]["persistence_mean"]}
                      for method in common}
        winners = [method for method, row in sorted(methods.items()) if row["mean_paired_improvement"] > 0]
        sources[source] = {"independent_origin_id": origins[source], "common_comparisons": comparable,
                           "all_replayed_methods": sorted(methods), "all_methods_with_lower_fold_mean": winners,
                           "median_common_method_ratio": median(row["model_to_persistence_ratio"] for row in comparable.values())}

    ratios = {source: item["median_common_method_ratio"] for source, item in sources.items()}
    omit_one = {omit: median(value for source, value in ratios.items() if source != omit) for omit in sources}
    wins_by_method = {method: sum(item["common_comparisons"][method]["mean_paired_improvement"] > 0
                                  for item in sources.values()) for method in common}
    return {"task": "A1", "sources": sources, "common_methods": common, "source_count": len(sources),
            "all_paired_comparisons": sum(len(methods) for methods in by_source.values()),
            "common_method_comparisons": len(sources) * len(common),
            "common_method_comparisons_with_lower_fold_mean": sum(wins_by_method.values()),
            "source_count_below_persistence_by_method": wins_by_method,
            "sources_with_median_ratio_below_one": sum(value < 1 for value in ratios.values()),
            "median_of_source_medians": median(ratios.values()), "median_omitting_each_source": omit_one,
            "index_sha256": {name: sha256((index / name).read_bytes()).hexdigest()
                             for name in ("data-task-method.csv", "simple-references.csv")},
            "scope": "Use the intersection of methods with accepted independent replay across all verified A1 sources. "
                     "Compute model/reference fold-mean error ratios and give each source one median. "
                     "Omitting a source measures descriptive sensitivity of this panel."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path("docs/benchmark-index"))
    args = parser.parse_args()
    result = summarize(args.runs, args.index, Registry.load().by_source)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
