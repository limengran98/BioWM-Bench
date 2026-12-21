"""Reference scoring primitives for frozen task cards."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from typing import Iterable, Optional, Sequence, Tuple


def normalized_error(truth, prediction, scales, *, squared=False):
    """Score time × feature matrices using training-only scales."""
    if len(truth) != len(prediction) or not scales:
        raise ValueError("prediction, target and training scale coordinates are required")
    if any(not isfinite(scale) or scale <= 0 for scale in scales):
        raise ValueError("training scales must be finite and positive")
    errors = []
    for expected, actual in zip(truth, prediction):
        if len(expected) != len(scales) or len(actual) != len(scales):
            raise ValueError("prediction, target and training scales have different feature counts")
        for value, estimate, scale in zip(expected, actual, scales):
            if value is None:
                continue
            if not isfinite(value) or estimate is None or not isfinite(estimate):
                raise ValueError("scored values need finite observations and predictions")
            error = abs(value - estimate) / scale
            errors.append(error ** 2 if squared else error)
    if not errors:
        return None
    mean_error = fsum(errors) / len(errors)
    return sqrt(mean_error) if squared else mean_error


def energy_distance(truth, sampled):
    """Empirical V-statistic in a shared, frozen feature space.

    Complexity is quadratic in the number of cells. Subsample reproducibly
    under the task card before calling with large populations.
    """
    if not truth or not sampled:
        return None
    width = len(truth[0])
    if width == 0 or any(
        len(row) != width or any(not isfinite(value) for value in row)
        for population in (truth, sampled) for row in population
    ):
        raise ValueError("samples must be finite and occupy the same feature space")

    def mean_distance(left, right):
        return fsum(sqrt(fsum((a - b) ** 2 for a, b in zip(x, y)))
                    for x in left for y in right) / (len(left) * len(right))

    return max(0.0, 2 * mean_distance(truth, sampled)
               - mean_distance(truth, truth) - mean_distance(sampled, sampled))


def budget_auc(points: Sequence[Tuple[float, float]], *, max_budget: float) -> Optional[float]:
    """Trapezoidal average on an identical budget interval for all competitors."""
    if not isfinite(max_budget) or max_budget < 0:
        raise ValueError("maximum budget must be finite and nonnegative")
    if not points or points[0][0] != 0 or points[-1][0] != max_budget:
        raise ValueError("budget curve must span zero to the frozen budget")
    if any(not isfinite(b) or not isfinite(y) for b, y in points):
        raise ValueError("budget and error must be finite")
    segments = []
    for (left, a), (right, b) in zip(points, points[1:]):
        if right <= left:
            raise ValueError("budget coordinates must be strictly increasing")
        segments.append((right - left) * (a + b) / 2)
    return fsum(segments) / max_budget if max_budget else None


@dataclass(frozen=True)
class Score:
    source_id: str
    independent_unit_id: str
    value: Optional[float]
    status: str
    reason: Optional[str] = None


def summarize_scores(rows: Iterable[Score]):
    """Summarize one metric, method, split, track and reporting stratum.

    The caller supplies scores after window-level reduction. Repeated seeds,
    horizons and task types are separate strata. Missing entries are counted.
    """
    by_source = defaultdict(list)
    by_status = defaultdict(int)
    seen = set()
    sources = set()
    for row in rows:
        sources.add(row.source_id)
        identity = (row.source_id, row.independent_unit_id)
        if identity in seen:
            raise ValueError(f"duplicate independent unit in metric stratum: {identity}")
        seen.add(identity)
        by_status[row.status] += 1
        if row.status == "scored":
            if row.value is None or not isfinite(row.value):
                raise ValueError("a scored unit needs a finite score")
            by_source[row.source_id].append(row.value)
        elif row.status not in {"not_applicable", "not_run", "missing_truth"} or row.value is not None:
            raise ValueError("unscored unit requires a recognized status and no numeric score")

    summary = {}
    for source in sorted(sources):
        values = by_source[source]
        summary[source] = {"value": fsum(values) / len(values) if values else None,
                           "scored_units": len(values), "unit_values": values}
    scores = [source["value"] for source in summary.values() if source["value"] is not None]
    return {"sources": summary, "by_status": dict(by_status), "scored_sources": len(scores),
            "source_macro": fsum(scores) / len(scores) if scores else None}


def error_gain(reference: float, updated: float) -> float:
    if not isfinite(reference) or not isfinite(updated):
        raise ValueError("comparison scores must be finite")
    return reference - updated


def confirmed_hits(confirmed: Iterable[bool]) -> int:
    """Count hits from revealed measured labels against a frozen criterion."""
    total = 0
    for outcome in confirmed:
        if not isinstance(outcome, bool):
            raise ValueError("each measured label must confirm or rule out a hit")
        total += int(outcome)
    return total


def brier(probability: float, observed: bool) -> float:
    if not isfinite(probability) or not 0 <= probability <= 1 or not isinstance(observed, bool):
        raise ValueError("Brier score requires an event probability and a known binary outcome")
    return (probability - int(observed)) ** 2


def sample_crps(observed: float, samples: Sequence[float]) -> float:
    if not isfinite(observed) or not samples or any(not isfinite(x) for x in samples):
        raise ValueError("CRPS requires finite observations and forecast samples")
    n = len(samples)
    absolute_error = fsum(abs(x - observed) for x in samples) / n
    half_pairwise = fsum((2 * index - n + 1) * x for index, x in enumerate(sorted(samples))) / n ** 2
    return max(0.0, absolute_error - half_pairwise)


def nll(log_density: float) -> float:
    if not isfinite(log_density):
        raise ValueError("NLL requires a finite model log density on the declared observation space")
    return -log_density


def interval_stats(observed: float, lower: float, upper: float) -> Tuple[bool, float]:
    if not all(isfinite(x) for x in (observed, lower, upper)) or lower > upper:
        raise ValueError("interval scores require a finite observation and ordered bounds")
    return lower <= observed <= upper, upper - lower
