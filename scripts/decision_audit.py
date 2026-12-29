"""Reconstruct all H100 actions from archived pre-read priorities and audit the score tables."""
from collections import defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("reports/decision_expanded")
CODES = tuple(f"B{i:02d}" for i in range(1,9))
RULES = ("disagreement","own","recent","fixed","blind","own_blind","none","full")
SCORES = (*RULES,"random")
GROUP = ("mode","budget","model","source","fold","acquisition","batch","origin")
CELL = ("source","fold","acquisition","batch","origin","unit")
CONTRASTS = [("random","disagreement"),("recent","disagreement"),("fixed","disagreement"),
             ("blind","disagreement"),("random","own"),("recent","own"),("own_blind","own"),
             ("own","disagreement")]


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT/name).open("w",newline="") as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped(rows, fields):
    bins=defaultdict(list)
    for row in rows:
        bins[tuple(row[f] for f in fields)].append(row)
    return bins


def match(x,y):
    if not isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-12):
        raise ValueError((x,y))


def validate_source(src,nfold):
    tables = {}
    probes = []
    times=defaultdict(float)
    used = []
    for fold in range(1,nfold+1):
        cohort = {}
        for suffix in ("panel","B01","B02","B06","B07","B08"):
            name=f"{src}_{fold}_{suffix}"
            path=ROOT/"primary"/(name+".csv")
            assert digest(path)==digest(ROOT/"replay"/path.name)
            for lane in ("primary","replay"):
                doc=json.loads((ROOT/lane/(name+".json")).read_text())
                sig=doc["signature"]
                assert (sig["source"], sig["fold"],sig["lane"])==(src,fold,lane)
                assert doc["scores"]==digest(path) and sig["protocol"]==digest(ROOT/"protocol.md")
                assert "H100" in sig["device"]
                assert sig["engine"]==digest(Path(__file__).with_name("decision_replay.py"))
                assert sig["helper"]==digest(Path(__file__).with_name("decision_pilot.py"))
                times[lane]+=doc["seconds"]
                if lane=="primary":
                    probes+=doc["cde_refinement"]
                    used.extend((fold,model) for model in sig["models"])
            rows=read(path)
            if cohort:
                assert set(cohort)=={tuple(r[k] for k in CELL) for r in rows}
            for r in rows:
                key=tuple(r[k] for k in CELL)
                existing=cohort.setdefault(key,{})
                assert all(existing[k]==r[k] for k in existing.keys()&r.keys())
                existing.update(r)
        tables.update(cohort)
    assert sorted(used)==[(f,code) for f in range(1,nfold+1) for code in CODES]
    episodes=grouped(tables.values(),CELL[:-1])
    records=read(ROOT/"primary"/(src+"_decisions.csv"))
    doc=json.loads((ROOT/(src+"_rollout.json")).read_text())
    assert doc["decisions"]==digest(ROOT/"primary"/(src+"_decisions.csv"))==digest(ROOT/"replay"/(src+"_decisions.csv"))
    assert doc["code"]==digest(Path(__file__).with_name("decision_rollout.py"))
    assert len(records)==len(episodes)*32==len(grouped(records,GROUP))
    checked=0
    changed=0
    skipped=0
    for group,seq in grouped(records,GROUP[:-1]).items():
        mode,budget,code=group[:3]
        old={}
        first={}
        prev_prob={}
        for idx,r in enumerate(sorted(seq,key=lambda z:int(z["origin"]))):
            assert int(r["origin"])==7+4*idx and int(r["initial"])==int(idx==0)
            raw=episodes[tuple(r[k] for k in CELL[:-1])]
            raw=sorted(raw,key=lambda z:z["unit"])
            names=[z["unit"] for z in raw]
            n=len(names)
            k=1 if budget=="one" else n//2
            assert n==int(r["units"]) and k==int(r["k"]) and 0<k<n
            if not idx:
                first={z["unit"]:float(z["spread_1"]) for z in raw}
            valid=all(int(float(z["scored"]))>0 for z in raw)
            assert valid==bool(int(r["valid"]))
            reset=mode=="single" or idx==0
            expected_random=0.
            prob=k/n
            for z in raw:
                p=1. if reset else prev_prob.get(z["unit"],0.)
                for previous,w in ((0,1-p),(1,p)):
                    for current,u in ((0,1-prob),(1,prob)):
                        expected_random+=w*u*float(z[f"loss_{code}_{previous}{current}"])/n
            if valid:
                match(expected_random,r["random"])
            else:
                skipped+=1
                assert all(r[k]=="" for k in SCORES)
            for rule in RULES:
                history=set(names) if reset else old[rule]&set(names)
                mask=sum(1<<i for i,name in enumerate(names) if name in history)
                assert mask==int(r["past_"+rule]),(group,idx,rule)
                def priority(z):
                    prior=int(z["unit"] in history)
                    if rule in ("blind","own_blind") and not reset:
                        prior=0
                    if rule=="recent":
                        return float(z["recent"])
                    if rule=="fixed":
                        return first[z["unit"]]
                    col="priority_"+code if rule in ("own","own_blind") else "spread"
                    return float(z[f"{col}_{prior}"])
                order=sorted(raw,key=lambda z:(-priority(z),z["unit"]))
                count={"none":0,"full":n}.get(rule,k)
                chosen={z["unit"] for z in order[:count]}
                mask=sum(1<<i for i,name in enumerate(names) if name in chosen)
                assert mask==int(r["pick_"+rule]),(group,idx,rule)
                old[rule]=chosen
                if valid:
                    values=[float(z["loss_{}_{}{}".format(code,int(z["unit"] in history),
                                  int(z["unit"] in chosen))]) for z in raw]
                    match(mean(values),r[rule])
                checked+=1
            if mode=="multi" and idx and valid and budget=="one" and code=="B03":
                changed+=int(old["disagreement"]!=old["blind"])
            prev_prob={name:prob for name in names}
    valid=[r for r in records if int(r["valid"])]
    assert skipped%32==0
    coverage=dict(source=src,folds=nfold,batches=len(grouped(records,("acquisition","batch"))),
                  rounds=len(episodes),excluded=skipped//32,scored=len(valid)//32,
                  after_initial=sum(int(r["initial"])==0 for r in valid)//32,
                  actions_checked=checked,feedback_changed_choices=changed,
                  primary_seconds=round(times["primary"],3),replay_seconds=round(times["replay"],3),
                  max_cde_mean=max(x["mean"] for x in probes),max_cde_abs=max(x["maximum"] for x in probes))
    return valid,coverage


def collapse(rows,level):
    keys=GROUP[:level]
    out=[]
    for key,sub in sorted(grouped(rows,keys).items()):
        out.append({**dict(zip(keys,key)),**{s:mean(float(z[s]) for z in sub) for s in SCORES}})
    return out


def summarize(data,tag):
    batches=collapse(data,7)
    acqs=collapse(batches,6)
    folds=collapse(acqs,5)
    summary=collapse(folds,4)
    write(tag+"acquisitions.csv",acqs)
    write(tag+"folds.csv",folds)
    by_group=grouped(folds,GROUP[:4])
    comparisons=[]
    for row in summary:
        sub=by_group[tuple(row[k] for k in GROUP[:4])]
        row["n_folds"]=len(sub)
        for ref,rule in CONTRASTS:
            diffs=[r[ref]-r[rule] for r in sub]
            delta=mean(diffs)
            pct=100*delta/row[ref]
            win=sum(d>1.e-12 for d in diffs)
            comparisons.append(dict(**{k:row[k] for k in GROUP[:4]},reference=ref,policy=rule,
                                    mean_delta=delta,sd_delta=stdev(diffs),relative_pct=pct,
                                    wins=win,ties=sum(abs(d)<=1e-12 for d in diffs),folds=len(sub)))
            row[f"{rule}_vs_{ref}_pct"]=pct
            row[f"{rule}_vs_{ref}_wins"]=win
    write(tag+"summary.csv",summary)
    write(tag+"contrasts.csv",comparisons)
    return summary


def verify_pilot(rows):
    pilot=ROOT.parent/"decision_pilot/episodes.csv"
    if not pilot.is_file():
        pilot=ROOT/"pilot_reference.csv"
    ref={(r["source"],r["fold"],r["acquisition"],r["batch"],r["origin"],r["budget"],r["model"]):r
         for r in read(pilot)}
    checks=0
    for r in rows:
        if r["mode"]!="single" or r["model"] not in ("B03","B04","B05"):
            continue
        item=ref.pop(tuple(r[k] for k in (*CELL[:-1],"budget","model")))
        for k in ("recent","random","own","disagreement","none","full"):
            match(item["own_change" if k=="own" else k],r[k])
            checks+=1
    assert not ref
    return checks


def main():
    data,counts=[],[]
    for source,n in (("S05",2),("S06",4),("S07",4)):
        results,coverage=validate_source(source,n)
        print(coverage)
        counts.append(coverage)
        data+=results
    checked=verify_pilot(data)
    write("counts.csv",counts)
    summary=summarize(data,"")
    follow=summarize([r for r in data if r["initial"]=="0"],"later_")
    assert len(summary)==len(follow)==96
    assert {r["model"] for r in summary}==set(CODES)
    print("Verified",len(summary),"settings and",checked,"pilot scores")
    evidence=dict(protocol=digest(ROOT/"protocol.md"),pilot_checks=checked,settings=len(summary),
                  totals=counts,source_code={p.name:digest(p) for p in Path("scripts").glob("decision_*.py")
                                           if p.stem in ("decision_pilot","decision_replay","decision_rollout","decision_audit")},
                  outputs={str(p.relative_to(ROOT)):digest(p) for p in sorted(ROOT.rglob("*"))
                           if (p.suffix in (".csv",".json") and p.name!="verification.json")})
    (ROOT/"verification.json").write_text(json.dumps(evidence,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
