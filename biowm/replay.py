"""Budget and reveal bookkeeping for already measured offline outcomes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import Generic, Mapping, Sequence, Tuple, TypeVar

from .interfaces import Candidate

Outcome = TypeVar("Outcome")


@dataclass(frozen=True)
class Reveal(Generic[Outcome]):
    round_index: int
    candidate_ids: Tuple[str, ...]
    cost: Decimal
    total_spent: Decimal
    outcomes: Tuple[Outcome, ...]


def _cost(value: float) -> Decimal:
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("cost and budget must be numeric") from exc
    if not result.is_finite() or result < 0:
        raise ValueError("cost and budget must be finite and nonnegative")
    return result


class OfflineReplay(Generic[Outcome]):
    """Evaluator-owned replay. Models receive available candidates and purchased outcomes."""

    def __init__(
        self,
        candidates: Sequence[Candidate],
        measured_outcomes: Mapping[str, Outcome],
        budget: float,
        *,
        batch_limit: int,
        feedback_order: Sequence[str] = (),
        withheld_units: Sequence[str] = (),
        public_fields: Sequence[str] = (),
    ) -> None:
        allowed = set(public_fields)
        self._candidates = {
            candidate.id: replace(candidate, metadata={key: value for key, value in candidate.metadata.items()
                                                       if key in allowed})
            for candidate in candidates
        }
        self._outcomes = dict(measured_outcomes)
        if len(self._candidates) != len(candidates) or "" in self._candidates:
            raise ValueError("candidates must have unique nonempty IDs")
        if self._candidates.keys() != self._outcomes.keys() or any(
            outcome is None for outcome in self._outcomes.values()
        ):
            raise ValueError("every candidate must have an actual measured outcome")
        if not isinstance(batch_limit, int) or isinstance(batch_limit, bool) or batch_limit < 1:
            raise ValueError("batch limit must be a positive integer")
        withheld = set(withheld_units)
        if any(not c.independent_unit_id or c.independent_unit_id in withheld for c in candidates):
            raise ValueError("missing independent unit or overlap with a withheld unit")
        self._costs = {candidate.id: _cost(candidate.cost) for candidate in candidates}
        if any(cost == 0 for cost in self._costs.values()):
            raise ValueError("each candidate cost must be positive")
        self._budget = _cost(budget)
        self._batch_limit = batch_limit
        self._history = []
        self._used = set()
        self._spent = Decimal(0)
        self._feedback_order = tuple(feedback_order)
        if self._feedback_order and (
            len(set(self._feedback_order)) != len(self._feedback_order)
            or set(self._feedback_order) - self._candidates.keys()
        ):
            raise ValueError("fixed feedback order contains repeated or unknown candidate IDs")

    @property
    def remaining(self) -> Decimal:
        return self._budget - self._spent

    @property
    def history(self) -> Tuple[Reveal[Outcome], ...]:
        return tuple(self._history)

    def available(self) -> Tuple[Candidate, ...]:
        if self._feedback_order:
            next_batch = []
            cost = Decimal(0)
            start = len(self._used)
            for cid in self._feedback_order[start:start + self._batch_limit]:
                cost += self._costs[cid]
                if cost > self.remaining:
                    break
                next_batch.append(self._candidates[cid])
            return tuple(next_batch)
        return tuple(self._candidates[cid] for cid in self._candidates
                     if cid not in self._used and self._costs[cid] <= self.remaining)

    def reveal(self, ids: Sequence[str]) -> Reveal[Outcome]:
        batch = tuple(ids)
        if not 1 <= len(batch) <= self._batch_limit or len(set(batch)) != len(batch):
            raise ValueError("invalid batch size or repeated candidate in the same query")
        if set(batch) - self._candidates.keys() or self._used.intersection(batch):
            raise ValueError("unknown or already queried candidate")
        if self._feedback_order:
            position = len(self._used)
            if batch != self._feedback_order[position:position + len(batch)]:
                raise ValueError("candidate query does not follow the fixed feedback order")
        cost = sum((self._costs[cid] for cid in batch), Decimal(0))
        if cost > self.remaining:
            raise ValueError("candidate batch exceeds remaining budget")
        spent = self._spent + cost
        event = Reveal(len(self._history) + 1, batch, cost, spent,
                       tuple(self._outcomes[cid] for cid in batch))
        self._used.update(batch)
        self._spent = spent
        self._history.append(event)
        return event
