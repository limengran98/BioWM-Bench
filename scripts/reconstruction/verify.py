"""Audit complete frozen coverage and optionally compare two independent result trees."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .common import CAT, OUT, groups, read


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root):
    pairs = read(root/"paired_groups.csv")
    summary = read(root/"comparisons.csv")
    assert len(pairs) == 967 == len(groups(pairs,"id","group"))
    assert len(summary)==238 and {r["result_id"] for r in CAT}==set(r["id"] for r in summary)
    assert Counter(r["task"] for r in summary)==dict(A1=104,A2=24,A3=3,A4=80,B=23,C=2,D=2)
    assert len(groups(summary,"model"))==15 and len(groups(summary,"source"))==23
    assert len(groups(summary,"model","source"))==142
    assert all(float(r["added_score"])>0 for r in pairs)
    s02 = read(root/"s02_fields.csv")
    ref = {(r["field"],r["policy"]):r for r in read("reports/icml_followup/s02_by_field.csv")}
    for (key,),rr in groups(s02,"policy").items():
        assert len(rr)==66 and len(groups(rr,"fold"))==5
        assert sum(int(r["peaks"]) for r in rr)==12416
        assert sum(int(r["origins"]) for r in rr)==601535
        if key in ("B01","B03","fixed"):
            old = {"B01":"ARX","B03":"GRU","fixed":"train_fixed"}[key]
            assert all(r["hits"]==ref[r["field"],old]["hits"] for r in rr)
    assert len(groups(read(root/"s02_direct.csv"),"split","field","policy","seed"))==1188
    assert len(groups(read(root/"m03_timing.csv"),"fold","channel","policy"))==66
    assert len(groups(read(root/"s09_paired.csv"),"fold","marker"))==57
    assert len([r for r in read(root/"budget_groups.csv") if r["stage"]=="auc"])==134
    by_fold = groups(read(root/"geometry.csv"),"source","ids","fold")
    terms = read(root/"energy_terms.tsv","\t")
    assert len(by_fold) == len(terms) == len(groups(terms,"source","ids","fold")) == 15
    assert sum(int(row["queries"]) for row in terms) == 1271
    for row in terms:
        ref, = by_fold[row["source"],row["ids"],row["fold"]]
        assert row["queries"] == row["queries_favor_cloud"] == ref["queries"]
        net = float(row["within"]) - float(row["penalty"])
        assert abs(net - float(row["net"])) < 1e-8
        assert abs(net - (float(ref["matched_point"]) - float(ref["matched_cloud"]))) < 1e-8
    return {p.name:digest(p) for p in sorted(root.glob("*.csv"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat",type=Path)
    args = parser.parse_args()
    files = verify(OUT)
    assert len(files)==44
    evidence = {"tables":files, "energy_terms":digest(OUT/"energy_terms.tsv"), "reference_catalog":digest(Path("biowm/reference_results_v1.json")),
                "group_archive":digest(Path("docs/report-figures/atlas_fold_source_data.tsv"))}
    receipt = OUT/"verification.json"
    if args.repeat:
        assert OUT.resolve()!=args.repeat.resolve()
        assert files==verify(args.repeat)
        assert evidence["energy_terms"]==digest(args.repeat/"energy_terms.tsv")
        evidence["independent_cpu_runs_with_identical_csv"]=2
        receipt.write_text(json.dumps(evidence,indent=2,sort_keys=True)+"\n")
    elif receipt.is_file():
        prior = json.loads(receipt.read_text())
        assert all(prior[k]==v for k,v in evidence.items())
    print("Verified 44 CSVs, 238 results, 967 group comparisons and 1,271 energy contrasts")


if __name__=="__main__":
    main()
