"""Contracts shared by dataset adapters, methods and evaluators."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence, Tuple, Union

Scalar = Union[int, float, str, bool]
Vector = Tuple[float, ...]
Matrix = Tuple[Vector, ...]


@dataclass(frozen=True)
class SourceFile:
    upstream_url: str
    local_path: Path
    sha256: str
    role: str


@dataclass(frozen=True)
class SourceCounts:
    independent_experiments: Optional[int] = None
    conditions: Optional[int] = None
    action_programs: Optional[int] = None
    cells: Optional[int] = None
    paired_cells: Optional[int] = None
    samples: Optional[int] = None
    prediction_windows: Optional[int] = None
    task_instances: Optional[int] = None


@dataclass(frozen=True)
class DataCard:
    source_id: str
    independent_origin_id: str
    source_version: str
    conversion_version: str
    license: str
    files: Tuple[SourceFile, ...]
    counts: SourceCounts
    species: str
    measurements_and_units: Mapping[str, str]
    biological_time_unit: str
    experiment_keys: Tuple[str, ...]
    pairing: str
    action_clock_and_visibility: str
    sampling_and_labeling_windows: str
    backgrounds_and_controls: str
    quality_and_missingness: str
    allowed_tasks: Tuple[str, ...]
    split_manifest: Path


@dataclass(frozen=True)
class SplitMember:
    id: str
    partition: str
    groups: Mapping[str, str]


def validate_splits(
    members: Iterable[SplitMember],
    partition_group_keys: Sequence[str],
    held_out_keys: Sequence[Tuple[str, ...]] = (),
    held_out_partitions: Sequence[str] = ("query", "test"),
) -> None:
    """Validate group ownership before any examples or windows are constructed.

    Axis keys add train-vs-held-out constraints without forbidding shared target
    backgrounds between independent support and query experiments.
    """
    if not partition_group_keys:
        raise ValueError("at least one independent grouping key is required")
    group_owners = {}
    train_axes = set()
    held_out_axes = set()
    seen = set()
    for member in members:
        if not member.id or not member.partition or member.id in seen:
            raise ValueError(f"empty or duplicate split member ID: {member.id!r}")
        seen.add(member.id)
        for key in partition_group_keys:
            value = member.groups.get(key)
            if not value:
                raise ValueError(f"{member.id}: missing grouping key {key}")
            identity = (key, value)
            owner = group_owners.setdefault(identity, member.partition)
            if owner != member.partition:
                raise ValueError(f"split overlap for {key}={value!r}: {owner} / {member.partition}")
        if member.partition == "train" or member.partition in held_out_partitions:
            bucket = train_axes if member.partition == "train" else held_out_axes
            for keys in held_out_keys:
                values = tuple(member.groups.get(key) for key in keys)
                if not keys or not all(values):
                    raise ValueError(f"{member.id}: missing held-out axis {keys}")
                bucket.add((keys, values))
    if not seen:
        raise ValueError("split manifest is empty")
    if train_axes & held_out_axes:
        raise ValueError(f"held-out axis overlaps training: {sorted(train_axes & held_out_axes)}")


@dataclass(frozen=True)
class SplitWindow:
    series_id: str
    partition: str
    history_start: float
    target_end: float


def validate_windows(windows: Iterable[SplitWindow]) -> None:
    """Reject a shared time point across partitions of the same underlying series."""
    by_series = defaultdict(list)
    for window in windows:
        start, end = window.history_start, window.target_end
        if not isfinite(start) or not isfinite(end) or start > end:
            raise ValueError(f"{window.series_id}: invalid window interval")
        by_series[window.series_id].append(window)
    for series_id, items in by_series.items():
        latest_end = {}
        for window in sorted(items, key=lambda item: item.history_start):
            for partition, end in latest_end.items():
                if partition != window.partition and end >= window.history_start:
                    raise ValueError(f"{series_id}: overlapping windows across partitions")
            latest_end[window.partition] = max(window.target_end,
                                               latest_end.get(window.partition, window.target_end))


@dataclass(frozen=True)
class Observation:
    channel: str
    sampled_at: float
    available_at: float
    value: Optional[float]
    entity_id: str
    missing_reason: Optional[str] = None


@dataclass(frozen=True)
class ObservationBlock:
    """One allowed modality at a given clock time, potentially a sparse snapshot."""
    channel: str
    sampled_at: float
    available_at: float
    values: Any
    feature_names: Tuple[str, ...]


@dataclass(frozen=True)
class ContextValue:
    value: Scalar
    known_at: float


@dataclass(frozen=True)
class Action:
    """An action interval on the biological clock.

    A future interval can be exposed if the full open-loop plan was announced.
    Start and stop visibility can also be evidenced independently by the log.
    """
    channel: str
    start: float
    stop: Optional[float]
    value: Scalar
    start_known_at: float
    stop_known_at: Optional[float] = None
    scheduled_at: Optional[float] = None
    open_loop: bool = True


@dataclass(frozen=True)
class VisibleAction:
    channel: str
    start: float
    stop: Optional[float]
    value: Scalar


@dataclass(frozen=True)
class PredictionRequest:
    example_id: str
    target_type: str
    origin: float
    targets_at: Tuple[float, ...]
    observations: Tuple[Union[Observation, ObservationBlock], ...]
    actions: Tuple[VisibleAction, ...]
    background: Mapping[str, Scalar]
    target_features: Tuple[str, ...]


def build_prediction_request(
    example_id: str,
    target_type: str,
    origin: float,
    targets_at: Sequence[float],
    observations: Iterable[Union[Observation, ObservationBlock]],
    actions: Iterable[Action],
    background: Mapping[str, ContextValue],
    *,
    observation_channels: Sequence[str],
    action_channels: Sequence[str],
    context_keys: Sequence[str],
    target_features: Sequence[str],
    observation_cutoff: Optional[float] = None,
    history_start: Optional[float] = None,
) -> PredictionRequest:
    """Project raw history to model inputs, with a shared scoring origin for A4."""
    cutoff = origin if observation_cutoff is None else observation_cutoff
    valid_grid = (
        isfinite(origin) and isfinite(cutoff) and cutoff <= origin and targets_at
        and all(isfinite(t) and t > origin for t in targets_at)
        and all(a < b for a, b in zip(targets_at, targets_at[1:]))
    )
    if not valid_grid:
        raise ValueError("target grid must be strictly increasing and after the scoring origin")
    if not target_features or len(set(target_features)) != len(target_features):
        raise ValueError("target feature names must be nonempty and unique")
    if history_start is not None and (not isfinite(history_start) or history_start > cutoff):
        raise ValueError("history start must be finite and no later than the observation cutoff")

    prefix = []
    for obs in observations:
        if not isfinite(obs.sampled_at) or not isfinite(obs.available_at) or obs.available_at < obs.sampled_at:
            raise ValueError("an observation must become available at or after sampling")
        if obs.channel in observation_channels and obs.available_at <= cutoff:
            if history_start is None or obs.sampled_at >= history_start:
                prefix.append(obs)

    visible_actions = []
    for action in actions:
        if action.channel not in action_channels:
            continue
        if not isfinite(action.start) or not isfinite(action.start_known_at):
            raise ValueError("action start and its availability must be finite")
        if action.stop is not None and (not isfinite(action.stop) or action.stop < action.start):
            raise ValueError("action stop must be finite and no earlier than start")
        if action.scheduled_at is not None and not isfinite(action.scheduled_at):
            raise ValueError("action schedule timestamp must be finite")
        if action.stop_known_at is not None and not isfinite(action.stop_known_at):
            raise ValueError("action stop availability must be finite")
        planned = (
            action.open_loop and action.scheduled_at is not None and action.scheduled_at <= origin
        )
        has_started = action.start <= origin and action.start_known_at <= origin
        if not planned and not has_started:
            continue
        stop_is_observed = (
            action.stop is not None and action.stop <= origin
            and action.stop_known_at is not None and action.stop_known_at <= origin
        )
        visible_stop = action.stop if planned or stop_is_observed else None
        visible_actions.append(VisibleAction(action.channel, action.start, visible_stop, action.value))

    visible_context = {key: item.value for key, item in background.items()
                       if key in context_keys and item.known_at <= origin}
    return PredictionRequest(example_id, target_type, origin, tuple(targets_at),
                             tuple(prefix), tuple(visible_actions), visible_context,
                             tuple(target_features))


@dataclass(frozen=True)
class ObservedTarget:
    """Evaluator-owned measured targets for one scoring unit and target grid.

    Time-indexed values can be points or unpaired populations. Missing numeric
    entries are represented by None. A task-specific evaluator may use sparse
    population matrices.
    """
    example_id: str
    independent_unit_id: str
    target_type: str
    targets_at: Tuple[float, ...]
    feature_names: Tuple[str, ...]
    value: Any
    pair_id: Optional[str] = None
    matched_control_id: Optional[str] = None
    missingness: Optional[Mapping[str, str]] = None


@dataclass(frozen=True)
class Prediction:
    example_id: str
    target_type: str
    targets_at: Tuple[float, ...]
    feature_names: Tuple[str, ...]
    point: Optional[Matrix] = None
    population_samples: Optional[Sequence[Matrix]] = None
    trajectory_samples: Optional[Sequence[Matrix]] = None
    event_probabilities: Optional[Mapping[str, float]] = None
    predictive_parameters: Optional[Mapping[str, Any]] = None

    def validate_against(self, target: ObservedTarget) -> None:
        if (self.example_id, self.target_type, self.targets_at, self.feature_names) != (
            target.example_id, target.target_type, target.targets_at, target.feature_names
        ):
            raise ValueError(f"{self.example_id}: prediction and target coordinates do not match")
        if self.target_type == "paired" and not target.pair_id:
            raise ValueError(f"{target.example_id}: measured pair key is required")
        if self.target_type in {"population", "endpoint"}:
            if self.point is not None or self.trajectory_samples is not None:
                raise ValueError("unpaired population and endpoint labels require distribution outputs")
        elif self.population_samples is not None:
            raise ValueError("paired and trajectory tasks require aligned outputs")
        if self.point is not None and (
            len(self.point) != len(self.targets_at)
            or any(len(row) != len(self.feature_names) for row in self.point)
        ):
            raise ValueError("point predictions do not match the declared coordinates")
        if self.population_samples is not None and (
            len(self.population_samples) != len(self.targets_at)
            or any(len(row) != len(self.feature_names) for sample in self.population_samples for row in sample)
        ):
            raise ValueError("population samples do not match the declared coordinates")


@dataclass(frozen=True)
class RunConfig:
    source_id: str
    source_version: str
    protocol_version: str
    method_id: str
    method_revision: str
    seed: int
    track: str
    implementation_scope: str


@dataclass(frozen=True)
class TaskCard:
    task: str
    variant: str
    version: str
    target_type: str
    split_axis: str
    primary_metric: str
    metric_options: Mapping[str, Any]
    observation_channels: Tuple[str, ...]
    context_keys: Tuple[str, ...]
    action_channels: Tuple[str, ...]
    target_features: Tuple[str, ...]
    time_unit: str
    horizons: Tuple[float, ...]
    history_lengths: Tuple[float, ...]
    event_definitions: Mapping[str, Any]
    feedback_or_selection: Optional[Mapping[str, Any]] = None


class DatasetAdapter(Protocol):
    def data_card(self, manifest: Path) -> DataCard:
        """Resolve and verify the version, audit and local file metadata."""
        ...

    def examples(
        self, manifest: Path, task: str, variant: str, partition: str
    ) -> Iterable[Tuple[PredictionRequest, ObservedTarget]]:
        """Build examples from a frozen local split. The evaluator owns target labels."""
        ...

    def task_card(self, manifest: Path, task: str, variant: str) -> TaskCard:
        ...


class Predictor(Protocol):
    def fit(self, training: Iterable[Tuple[PredictionRequest, ObservedTarget]], run: RunConfig) -> None:
        ...

    def predict(self, request: PredictionRequest) -> Prediction:
        ...


class FeedbackPredictor(Predictor, Protocol):
    def update(
        self, revealed: Iterable[Tuple[PredictionRequest, ObservedTarget]],
        *, strategy: str, round_index: int
    ) -> None:
        ...


@dataclass(frozen=True)
class Candidate:
    id: str
    independent_unit_id: str
    cost: float
    metadata: Mapping[str, Scalar]


class ReplaySelector(Protocol):
    def select(self, candidates: Sequence[Candidate], remaining_budget: float, batch_limit: int) -> Sequence[str]:
        ...


class Metric(Protocol):
    def __call__(
        self, prediction: Prediction, target: ObservedTarget, options: Mapping[str, Any]
    ) -> Optional[float]:
        """Return an example score, or None if undefined."""
        ...


class Evaluation(Protocol):
    def score(
        self, task: TaskCard, prediction: Prediction, target: ObservedTarget, run: RunConfig
    ) -> Mapping[str, Optional[float]]:
        """Apply task metrics to evaluator-owned labels and retain undefined values."""
        ...
