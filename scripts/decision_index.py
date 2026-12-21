"""Create a single index for tasks G (measurement selection) and H (timing)."""
from collections import Counter
import csv

from scripts.decision_audit import ROOT, read, write, grouped
from scripts.timing_catalog import export


def main():
    library = ROOT.parent / "reconstruction"
    with (library/"paired_statistics.tsv").open() as stream:
        prior=list(csv.DictReader(stream,delimiter="\t"))
    old=[r for r in prior if r["task"]=="D"]
    assert len(old)==2 and len(prior)==238
    index=[dict(id=r["id"],scope="original",source=r["source"],model=r["code"],
                task="selection",regime="plate",budget="16 of 32",folds=r["n"],metric="energy distance",
                evidence="reports/reconstruction/paired_statistics.tsv") for r in old]
    settings=read(ROOT/"summary.csv")
    assert len(settings)==len(grouped(settings,["source","mode","model","budget"]))==96
    for i,row in enumerate(settings,1):
        regime=row["mode"]
        index.append(dict(id=f"R{i:03d}",scope="expanded",source=row["source"],model=row["model"],
                          task="selection",regime=regime,budget=row["budget"],folds=row["n_folds"],
                          metric="nMAE",evidence="reports/decision_expanded/summary.csv"))
    index.extend(export())
    assert len({r["id"] for r in index}) == len(index) == 114
    write("decision_index.csv", index)
    print("Decision index", len(index), Counter(r["regime"] for r in index))


if __name__ == "__main__":
    main()
