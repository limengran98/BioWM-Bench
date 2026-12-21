"""Score a user-written location policy on 96 fixed-forecaster Task G settings.

Run from a checkout with Python 3.10+. No third-party packages or GPU needed.
The callback is trusted local Python code. This is an open offline evaluation.
"""
import argparse
import csv
import hashlib
import json
import math
import runpy
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from typing import NamedTuple

ARCHIVE = Path(__file__).resolve().parents[1] / "reports" / "decision_expanded"
SOURCES = {"S05": 2, "S06": 4, "S07": 4}
MODELS = tuple(f"B{i:02d}" for i in range(1, 9))
MODES = ("single", "multi")
BUDGETS = ("one", "half")
KEY = ("mode", "budget", "model", "source")
BATCH = ("source", "fold", "acquisition", "batch")
LOCATION = (*BATCH, "origin", "unit")


class Candidate(NamedTuple):
    unit: str
    priority: float
    disagreement: float
    recent: float
    history_visible: bool


class Round(NamedTuple):
    model: str
    mode: str
    budget: str
    origin: int
    k: int
    candidates: tuple[Candidate, ...]


def ranked(field):
    """Descending score, then lexicographic unit ID, as in decision_rollout."""
    def select(view):
        order = sorted(view.candidates, key=lambda c: (-getattr(c, field), c.unit))
        return [c.unit for c in order[:view.k]]
    return select


BUILTINS = {"own": ranked("priority"), "disagreement": ranked("disagreement"),
            "recent": ranked("recent")}


def load_policy(value):
    if value in BUILTINS:
        return BUILTINS[value]
    select = runpy.run_path(value).get("select")
    if not callable(select):
        raise ValueError(f"{value} must define select(view)")
    return select


def choose(select, view):
    ids = select(view)
    if not isinstance(ids, (list, tuple)) or not all(isinstance(i, str) for i in ids):
        raise ValueError("select(view) must return a list or tuple of string unit IDs")
    if len(ids) != view.k or len(set(ids)) != view.k:
        raise ValueError(f"select(view) must return exactly {view.k} distinct unit IDs")
    if not set(ids) <= {c.unit for c in view.candidates}:
        raise ValueError("select(view) returned an unknown unit ID")
    return frozenset(ids)


def rollout(rounds, model, mode, budget, select):
    """One batch, in chronological order. Only the Round value goes to select."""
    previous = frozenset()
    for index, origin in enumerate(sorted(rounds)):
        rows = sorted(rounds[origin], key=lambda r: r["unit"])
        units = tuple(r["unit"] for r in rows)
        n = len(rows)
        if origin != 7 + 4 * index or len(set(units)) != n or not 2 <= n <= 50:
            raise ValueError("Invalid acquisition clock or candidate set")
        k = 1 if budget == "one" else n // 2
        visible = set(units) if index == 0 or mode == "single" else previous.intersection(units)
        candidates = []
        for r in rows:
            u = r["unit"]
            p = int(u in visible)
            candidates.append(Candidate(u, float(r[f"priority_{model}_{p}"]),
                                        float(r[f"spread_{p}"]), float(r["recent"]), bool(p)))
        picked = choose(select, Round(model, mode, budget, origin, k, tuple(candidates)))
        previous = picked  # An unscored round still changes the next decision.
        score = None
        if all(int(float(r["scored"])) > 0 for r in rows):
            losses = []
            for r in rows:
                u = r["unit"]
                flags = f"{int(u in visible)}{int(u in picked)}"
                losses.append(float(r[f"loss_{model}_{flags}"]))
            score = mean(losses)
            if not math.isfinite(score):
                raise ValueError("Nonfinite scored loss")
        yield origin, units, visible, picked, score


def records(name, hashes):
    path = ARCHIVE / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
        raise ValueError(f"Archive checksum mismatch for {name}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row, fields):
    return tuple(row[c] for c in fields)


def read_batches(source, fold, hashes):
    """Join the three-model panel and the five individual forecaster tables."""
    merged = {}
    for part in ("panel", "B01", "B02", "B06", "B07", "B08"):
        path = f"primary/{source}_{fold}_{part}.csv"
        rows = records(path, hashes)
        keys = [key(r, LOCATION) for r in rows]
        if len(set(keys)) != len(rows) or (merged and list(merged) != keys):
            raise ValueError(f"Location keys do not match in {path}")
        for loc, row in zip(keys, rows):
            prior = merged.setdefault(loc, {})
            if any(prior[k] != row[k] for k in prior.keys() & row.keys()):
                raise ValueError(f"Conflicting location metadata in {path}")
            prior.update(row)
    batches = defaultdict(lambda: defaultdict(list))
    for row in merged.values():
        batches[key(row, BATCH)][int(row["origin"])].append(row)
    return batches


def collapse(groups):
    """Average children equally within each parent, never by cell count."""
    parent = defaultdict(list)
    for child, value in groups.items():
        parent[child[:-1]].append(value)
    return {k: mean(values) for k, values in parent.items()}


def check_score(value, reference):
    if not math.isclose(value, float(reference), rel_tol=1e-11, abs_tol=1e-12):
        raise ValueError(f"Replay differs from archive: {value} vs {reference}")


def check_action(record, rule, units, visible, picked, score):
    for field, ids in (("past", visible), ("pick", picked)):
        mask = sum(1 << i for i, unit in enumerate(units) if unit in ids)
        if int(record[f"{field}_{rule}"]) != mask:
            raise ValueError(f"Incorrect {field} mask for {rule}")
    if bool(int(record["valid"])) != (score is not None):
        raise ValueError("Round eligibility differs from archive")
    if score is not None:
        check_score(score, record[rule])


def evaluate(select, *, check_rule=None):
    """Return a list of 96 score dictionaries for a trusted select(view) callback."""
    hashes = json.loads((ARCHIVE / "verification.json").read_text(encoding="utf-8"))["outputs"]
    scores = {}
    for source, count in SOURCES.items():
        if check_rule:
            actions = {key(r, KEY + BATCH[1:] + ("origin",)): r
                       for r in records(f"primary/{source}_decisions.csv", hashes)}
        for fold in range(1, count + 1):
            for batch, rounds in read_batches(source, fold, hashes).items():
                for mode, budget, model in product(MODES, BUDGETS, MODELS):
                    prefix = (mode, budget, model, *batch)
                    for t, units, visible, picked, loss in rollout(rounds, model, mode, budget, select):
                        identity = (*prefix, str(t))
                        if check_rule:
                            check_action(actions.pop(identity), check_rule, units, visible, picked, loss)
                        if loss is not None:
                            scores[identity] = loss
        if check_rule and actions:
            raise ValueError("Archived actions missing from replay")
    # Locations were averaged in rollout. Collapse rounds, batches,
    # acquisitions, then folds to obtain one nMAE per setting.
    folds = collapse(collapse(collapse(scores)))
    means = collapse(folds)
    if len(scores) != 482 * 32 or len(folds) != 320 or len(means) != 96:
        raise ValueError("Incomplete Task G replay")
    if check_rule:
        for ref in records("folds.csv", hashes):
            check_score(folds[key(ref, KEY + ("fold",))], ref[check_rule])
    results = []
    for ref in records("summary.csv", hashes):
        identity = key(ref, KEY)
        loss = means.pop(identity)
        if check_rule:
            check_score(loss, ref[check_rule])
        random = float(ref["random"])
        results.append(dict(zip(KEY, identity), folds=int(ref["n_folds"]), nMAE=loss,
                            random=random, improvement_vs_random_pct=100*(random-loss)/random,
                            own=float(ref["own"]), disagreement=float(ref["disagreement"])))
    if means:
        raise ValueError("Missing published summaries")
    return results


def validate():
    """Compare choices, histories, round losses, fold scores and all final means."""
    rows = {}
    for rule in ("own", "disagreement"):
        for r in evaluate(BUILTINS[rule], check_rule=rule):
            ident = key(r, KEY)
            row = rows.setdefault(ident, dict(zip(KEY, ident), folds=r["folds"]))
            row[rule + "_replayed"] = r["nMAE"]
            row[rule + "_archived"] = r[rule]
            row[rule + "_abs_diff"] = abs(r["nMAE"] - r[rule])
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--policy", help="Local trusted Python file defining select(view), or own, disagreement, recent")
    action.add_argument("--validate", action="store_true", help="Check both primary rules against the archive")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path")
    args = parser.parse_args()
    if ARCHIVE in args.output.resolve().parents:
        parser.error("Write the output outside the frozen decision archive")
    rows = validate() if args.validate else evaluate(load_policy(args.policy))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'Validated' if args.validate else 'Scored'} {len(rows)} settings -> {args.output}")


if __name__ == "__main__":
    main()
