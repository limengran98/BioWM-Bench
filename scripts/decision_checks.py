"""Check the decision information boundary and random-budget expectation on an H100."""
from itertools import combinations
import json
from pathlib import Path

import torch

from biowm.registry import Registry
from scripts.decision_replay import CODES, OUT, load, predict, view, digest
from scripts.decision_rollout import RULES, score, simulate, verified_rows


@torch.inference_mode()
def main():
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name():
        raise ValueError("H100 is required")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(61221)
    base=Path("persistent/biowm-share/payload/runs/S06/a1-figure3-v1")
    norm=json.loads((base/"fold-1.metrics.json").read_text())
    reg=Registry.load()
    x=torch.randn(32,8,2,device="cuda")
    tests=[]
    for code in CODES:
        model,_=load(reg,base,"S06",1,code,"primary",norm["train_center"],norm["train_scale"])
        for last,now in ((0,0),(1,0),(0,1)):
            poison=x.clone()
            if not last:
                poison[:,3]=1e4
            if not now:
                poison[:,7]=-1e4
            inputs=[view(v,last,now) for v in (x,poison)]
            a,b=[predict(model,code,h,3.5,2,None) for h in inputs]
            assert torch.equal(a,b),code
            tests.append([code,last,now])
    # Uniform draws are independent across rounds, not across positions in each draw.
    n=6
    losses=torch.rand(4,8,n,device="cuda",dtype=torch.float64)
    ks=torch.tensor([1.,3.],device="cuda",dtype=torch.float64)
    bernoulli=(ks/n)[None,:,None,None].expand(2,2,1,n)
    dummy=torch.zeros(2,2,len(RULES),8,n,dtype=torch.bool,device="cuda")
    actual=score(dummy,dummy,losses,bernoulli,ks)[1,:,-1]
    for j,k in enumerate((1,3)):
        masks=torch.tensor([[int(i in subset) for i in range(n)]
                            for subset in combinations(range(n),k)],device="cuda")
        ids=(2*masks[:,None,:]+masks[None,:,:]).reshape(-1,n)
        scored=losses.permute(0,2,1)[ids,torch.arange(n,device="cuda")]
        torch.testing.assert_close(scored.mean((0,1)),actual[j],atol=1e-12,rtol=0)
    # Scramble outcome tables and remove scoring for an intermediate round.
    # Later actions must stay fixed even when the prior round has no labels.
    sample=verified_rows("S06",1,"primary")
    group=sample[0]["acquisition"],sample[0]["batch"]
    series=[r for r in sample if (r["acquisition"],r["batch"])==group]
    original=simulate(series)
    fake=[{k:("999.123" if k.startswith("loss_") else v) for k,v in row.items()} for row in series]
    for r in fake:
        r["measured"]="0"
        if int(r["origin"])==11:
            r["scored"]="0"
    perturbed=simulate(fake)
    for a,b in zip(original,perturbed,strict=True):
        assert all(a[k]==b[k] for k in a if k.startswith(("past_","pick_")))
    assert any(a["valid"]!=b["valid"] for a,b in zip(original,perturbed))
    doc=dict(device=torch.cuda.get_device_name(),code=digest(Path(__file__)),
             hidden_value_tests=len(tests),hidden_tests=tests,exact_random_pairs=[36,400],
             outcome_perturbation_rows=len(original),status="passed")
    (OUT/"information_checks.json").write_text(json.dumps(doc,indent=2)+"\n")
    print("passed",len(tests),"hidden-value checks, 436 ordered budget pairs and",len(original),"outcome perturbation checks")


if __name__=="__main__":
    main()
