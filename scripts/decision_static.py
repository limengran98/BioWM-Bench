"""Hold the first ranking fixed and compare it with current rankings on matched rounds."""
import csv
from statistics import mean

import torch
from .decision_summary import ROOT, KEYS, group, save

METRICS = ("fixed", "current", "random", "changed")


def reduce(rows, keys):
    return [{**dict(zip(keys, k)), **{m: mean(r[m] for r in sub) for m in METRICS},
             "n": sum(r["n"] for r in sub)}
            for k, sub in sorted(group(rows, keys).items())]


def repeated(rows):
    blocks = group(rows, ("source", "fold", "acquisition", "batch"))
    for block, records in blocks.items():
        rounds = group(records, ("origin",))
        origins = sorted(rounds, key=lambda k: int(k[0]))
        first = {r["unit"]: int(r["rank_disagreement"]) for r in rounds[origins[0]]}
        for t in origins[1:]:
            now = rounds[t]
            if any(r["unit"] not in first for r in now):
                raise ValueError("unseen unit in the static comparison")
            order = sorted(now, key=lambda r: first[r["unit"]])
            if not all(int(r["scored"]) for r in now):
                continue
            yield block, t[0], order, len(order) == len(first)


def main():
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("H100 required")
    rows = []
    for src in ("S05", "S06", "S07"):
        with (ROOT / "primary" / f"{src}.csv").open() as f:
            rows.extend(csv.DictReader(f))
    batches = list(repeated(rows))
    by_size = {}
    for b in batches:
        by_size.setdefault(len(b[2]), []).append(b)
    compared = []
    for size, blocks in by_size.items():
        a = torch.tensor([[[float(r[k]) for k in ("before_B03","after_B03","rank_disagreement")]
                           for r in b[2]] for b in blocks], device="cuda", dtype=torch.float64)
        before, after, rank = a.unbind(-1)
        for label, k in (("one", 1), ("half", size // 2)):
            fixed = torch.arange(size, device="cuda")[None] < k
            current = rank <= k
            assert (current.sum(1) == k).all()
            results = torch.stack([torch.where(fixed,after,before).mean(1),
                                   torch.where(current,after,before).mean(1),
                                   (before+(k/size)*(after-before)).mean(1),
                                   (current!=fixed).any(1).double()], dim=1)
            for (block, origin, _, stable), vals in zip(blocks, results.tolist(), strict=True):
                for subset in (["all", "identical"] if stable else ["all"]):
                    src, fold, acq, batch = block
                    compared.append(dict(source=src, model="B03", budget=label, fold=fold, acquisition=acq,
                                         batch=batch, origin=origin, subset=subset, n=1, **dict(zip(METRICS, vals))))
    keys = ("subset", *KEYS)
    rows = compared
    for depth in (7, 6, 5, 4):
        rows = reduce(rows, keys[:depth])
        if depth == 5:
            folds = rows
    for row in rows:
        sub = [r for r in folds if all(r[k] == row[k] for k in keys[:4])]
        row["folds"] = len(sub)
        row["fold_wins"] = sum(r["current"] < r["fixed"] for r in sub)
        row["reduction_pct"] = 100 * (row["fixed"] - row["current"]) / row["fixed"]
        if row["budget"] == "one":
            print(row)
    save("static_rounds.csv", compared)
    save("static_folds.csv", folds)
    save("static_summary.csv", rows)


if __name__ == "__main__":
    main()
