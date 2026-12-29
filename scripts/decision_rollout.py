"""Replay adaptive and history-reset policies on H100 from verified local prediction tables."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import torch

from scripts.decision_replay import OUT, CODES, PROTOCOL
from scripts.decision_pilot import save, digest

SPLITS = {"S05":2,"S06":4,"S07":4}
KEY = ("source","fold","acquisition","batch","origin","unit")
RULES = ("disagreement","own","recent","fixed","blind","own_blind","none","full")
MODES = ("single","multi")
BUDGETS = ("one","half")
SCORES = (*RULES, "random")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verified_rows(source, fold, lane):
    merged = {}
    for name in ("panel","B01","B02","B06","B07","B08"):
        filename = f"{source}_{fold}_{name}.csv"
        path = OUT/lane/filename
        log = json.loads(path.with_suffix(".json").read_text())
        sig = log["signature"]
        if (sig["source"],sig["fold"],sig["lane"],sig["protocol"])!=(source,fold,lane,PROTOCOL):
            raise ValueError("unmatched input "+filename)
        if "H100" not in sig["device"] or log["scores"]!=digest(path):
            raise ValueError("invalid input "+filename)
        if sig["engine"] != digest(Path(__file__).with_name("decision_replay.py")):
            raise ValueError("prediction module changed")
        if sig["helper"] != digest(Path(__file__).with_name("decision_pilot.py")):
            raise ValueError("window module changed")
        table=read(path)
        keys = [tuple(r[k] for k in KEY) for r in table]
        if len(set(keys))!=len(table) or (merged and list(merged)!=keys):
            raise ValueError("different location cohort")
        for k,r in zip(keys,table):
            old=merged.setdefault(k,{})
            if any(old[f]!=r[f] for f in old.keys() & r.keys()):
                raise ValueError(f"metadata mismatch {k}")
            old.update(r)
    return list(merged.values())


def gpu_array(data):
    return torch.tensor(data,dtype=torch.float64,device="cuda")


def select(past, spread, own, recent, fixed, ks, first):
    # Dimensions are regime, budget, policy, prediction model, location.
    # Neither losses nor the availability of today's optional frame enter here.
    priorities = []
    for i,name in enumerate(RULES):
        visible = past[:,:,i]
        if name in ("blind","own_blind") and not first:
            visible = visible.clone()
            visible[1] = False
        if name in ("disagreement","blind"):
            q = torch.where(visible,spread[1],spread[0])
        elif name in ("own","own_blind"):
            q = torch.where(visible,own[1],own[0])
        else:
            q = (recent if name=="recent" else fixed).expand_as(visible)
        priorities.append(q)
    rank = torch.stack(priorities,dim=2).argsort(dim=-1,descending=True,stable=True).argsort(-1)
    picks = rank < ks[None,:,None,None,None]
    picks[:,:,RULES.index("none")] = False
    picks[:,:,RULES.index("full")] = True
    return picks


def score(past, picks, losses, prob, ks):
    outcome = torch.where(past,
                          torch.where(picks,losses[3],losses[2]),
                          torch.where(picks,losses[1],losses[0]))
    now = ks[None,:,None,None] / losses.shape[-1]
    unchosen = losses[0] + prob * (losses[2] - losses[0])
    chosen = losses[1] + prob * (losses[3] - losses[1])
    expected = unchosen + now*(chosen - unchosen)
    return torch.cat([outcome.mean(-1),expected.mean(-1).unsqueeze(2)],2)


def simulate(rows):
    by_round=defaultdict(list)
    for r in rows:
        by_round[int(r["origin"])].append(r)
    previous = None
    fixed = {}
    output = []
    for index,t in enumerate(sorted(by_round)):
        units = sorted(by_round[t],key=lambda r:r["unit"])
        labels = [r["unit"] for r in units]
        n = len(labels)
        if t != 7+4*index or not 2<=n<=50 or len(set(labels))!=n:
            raise ValueError("unexpected history clock or candidate count")
        ks = gpu_array([1,n//2])
        past = torch.ones((2,2,len(RULES),len(CODES),n),dtype=torch.bool,device="cuda")
        prob = gpu_array([1.,1.]).view(1,2,1,1).expand(2,2,1,n).clone()
        if previous is None:
            fixed = {r["unit"]:float(r["spread_1"]) for r in units}
        else:
            last, actions, last_ks = previous
            if not set(labels)<=fixed.keys():
                raise ValueError("first ranking does not cover a new candidate")
            inactive = len(last)
            link = torch.tensor([last.get(k,inactive) for k in labels],device="cuda")
            zero = torch.zeros_like(actions[...,:1])
            past[1] = torch.cat((actions,zero),dim=-1).index_select(-1,link)
            prob[1] = (link!=inactive).double()[None,None,:] * (last_ks[:,None,None]/len(last))
        spread = gpu_array([[float(r[f"spread_{p}"]) for r in units] for p in (0,1)])
        own = gpu_array([[[float(r[f"priority_{code}_{p}"]) for r in units] for code in CODES] for p in (0,1)])
        recent = gpu_array([float(r["recent"]) for r in units])
        initial = gpu_array([fixed[k] for k in labels])
        picks = select(past,spread,own,recent,initial,ks,index==0)
        previous = (dict(zip(labels,range(n))),picks[1],ks)
        # Scoring takes place after every action is fixed. Dropped rounds still
        # transmit actions so a missing label cannot change the next decision.
        usable = all(int(float(r["scored"]))>0 for r in units)
        losses = gpu_array([[[float(r[f"loss_{code}_{status}"]) for r in units]
                             for code in CODES] for status in ("00","01","10","11")])
        values = score(past,picks,losses,prob,ks)
        flags = torch.bitwise_left_shift(1,torch.arange(n,device="cuda"))
        packed = torch.cat((values,(picks*flags).sum(-1).double(),(past*flags).sum(-1).double()),2)
        result = packed.transpose(-1,-2).tolist()
        for im,mode in enumerate(MODES):
            for ib,budget in enumerate(BUDGETS):
                for code,nums in zip(CODES,result[im][ib],strict=True):
                    row = {k:units[0][k] for k in KEY[:-1]}
                    row.update(mode=mode,budget=budget,model=code,initial=int(index==0),
                               valid=int(usable),units=n,k=1 if ib==0 else n//2)
                    row.update({s:(v if usable else "") for s,v in zip(SCORES,nums)})
                    for off,kind in enumerate(("pick","past")):
                        start=len(SCORES)+off*len(RULES)
                        row.update({kind+"_"+rule:int(nums[start+j]) for j,rule in enumerate(RULES)})
                    output.append(row)
    return output


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sources",nargs="+",default=list(SPLITS),choices=list(SPLITS))
    args=p.parse_args()
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("H100 required")
    if digest(OUT / "protocol.md")!=PROTOCOL:
        raise RuntimeError("experiment protocol mismatch")
    for source in args.sources:
        for lane in ("primary","replay"):
            rows=[]
            for fold in range(1,1+SPLITS[source]):
                batches=defaultdict(list)
                for r in verified_rows(source,fold,lane):
                    batches[r["acquisition"],r["batch"]].append(r)
                for group in batches.values():
                    rows.extend(simulate(group))
            path=OUT/lane/f"{source}_decisions.csv"
            save(path,rows)
            print(source,lane,len(rows),digest(path)[:12],flush=True)
        if digest(OUT/"primary"/path.name)!=digest(OUT/"replay"/path.name):
            raise RuntimeError("different rollout decisions on replay")
        (OUT/(source+"_rollout.json")).write_text(json.dumps(dict(
            source=source,device=torch.cuda.get_device_name(),code=digest(Path(__file__)),
            decisions=digest(path),rows=len(rows),protocol=PROTOCOL),indent=2)+"\n")


if __name__=="__main__":
    main()
