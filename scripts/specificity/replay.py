"""CPU inference only. Run each model family in the corresponding frozen environment."""
import argparse
import json
import numpy as np
import torch
from .inputs import CACHE, SRC, rows, checkpoint, doc, pooled, tahoe, donors, cache


def state_predictor(ck, width):
    from biowm.o10_benchmark import make_state_model
    weights=ck.get("state_dict",ck)
    dim=weights["pert_encoder.0.weight"].shape[1]
    model=make_state_model(width,32,dim,"cpu").eval()
    model.load_state_dict(weights)
    def predict(x,codes):
        # Same circular padding as O03 and O07. Other cohorts have complete 32-cell sets.
        controls=torch.as_tensor(x,dtype=torch.float32)
        idx=torch.arange((len(x)+31)//32*32)%len(x)
        batch=controls[idx].reshape(-1,32,width)
        code=torch.as_tensor(codes,dtype=torch.float32).reshape(1,1,dim).expand(len(batch),32,dim)
        return model({"ctrl_cell_emb":batch,"pert_emb":code}).reshape(-1,width)[:len(x)].numpy()
    return predict


def cpa_predictor(ck,width,constituents):
    from biowm.o08_cpa import FIT, REVISION, upstream
    _,keys=upstream(SRC/"B11"/REVISION)
    from cpa._module import CPAModule
    keys.PERTURBATION_KEY="condition"
    keys.PERTURBATION_DOSAGE_KEY="dose"
    keys.MAX_COMB_LENGTH=constituents
    order=ck.get("perturbation_order",ck.get("perturbation_codes"))
    arch={k:v for k,v in FIT.items() if k not in ("epochs","batch_size","n_epochs_pretrain_ae","n_epochs_adv_warmup")}
    model=CPAModule(n_genes=width,n_perts=len(order),covars_encoder={},**arch).eval()
    model.load_state_dict(ck["state_dict"])
    def predict(x,tag):
        v=torch.tensor([order[k] for k in tag.split("+")],dtype=torch.long)
        parts=[]
        for batch in torch.as_tensor(x,dtype=torch.float32).split(FIT["batch_size"]):
            ids=v.repeat(len(batch),1)
            dose=torch.ones_like(ids,dtype=torch.float32)
            if tag=="PBS":
                dose.zero_()
            data={keys.X_KEY:batch,keys.PERTURBATION_KEY:torch.zeros((len(batch),1),dtype=torch.long),
                  keys.PERTURBATIONS:ids,keys.PERTURBATIONS_DOSAGES:dose}
            parts.append(model.get_expression(data,n_samples=1)["px"])
        return torch.cat(parts).numpy()
    return predict


def by_condition(i, f, metric, ck, state):
    root=metric.parent.parent
    make=lambda w: state_predictor(ck,w) if state else cpa_predictor(ck,w,2 if i==227 else 1)
    if i>=233:
        spec,_,test=donors(root,f)
        names=spec["conditions"]
        pred=make(test.shape[-1])
        values=np.stack([np.stack([pred(d[0],np.eye(len(names))[j] if state else name)
                                    for j,name in enumerate(names)]) for d in test])
        return {"query":values}
    if i>=229:
        spec,raw=tahoe(metric,f)
        pred=make(len(spec["genes"]))
        names=[json.dumps(g["condition"],sort_keys=True) for g in spec["groups"]]
        uniq=sorted(set(names))
        codes=[np.eye(len(uniq))[uniq.index(k)] if state else f"condition_{uniq.index(k)}" for k in names]
        return {key:np.stack([pred(x,c) for x,c in zip(raw[key+"_controls"],codes)])
                for key in ("query","support")}
    spec,fit,inputs,_=pooled(root,f,1 if i<=218 else 2)
    predict=make(fit["expression"].shape[1])
    def group(x,label):
        if i<=218:
            code=info[label]
            if state:
                assert ck["vocabulary"]==spec["training_targets"]
                return predict(x,code)
            return sum(w*(x if k=="NO-TARGET" else predict(x,k)).astype(float)
                       for k,w in zip(spec["training_targets"],code,strict=True) if w)
        if not state:
            return predict(x,label)
        vocabulary=ck["constituent_codes"] if i==228 else ck["target_codes"]
        return predict(x,sum(np.eye(len(vocabulary))[vocabulary[k]] for k in label.split("+")))
    info=doc(metric).get('query_codes')
    outputs={}
    for role,arr in inputs.items():
        tags=arr["conditions" if i>=227 else "targets"]
        x=arr["controls"]
        y=np.empty_like(x,dtype=float)
        for t in sorted(set(tags)):
            y[tags==t]=group(x[tags==t],t)
        outputs[role]=y
    return outputs


@torch.no_grad()
def replay(i,f,metric):
    ck=torch.load(checkpoint(metric),map_location="cpu",weights_only=True)
    if i in (219,220):
        return {"query":ck["prediction"].numpy()}
    if i in (214,216,221,224,227,228,229,230,231,232,233,234):
        return by_condition(i,f,metric,ck,metric.name.startswith("B13"))
    from .others import restore
    return restore(i,f,metric,ck)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids",type=int,nargs="+")
    p.add_argument("--first",action="store_true")
    args=p.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    for (i,f),metric in rows().items():
        if i not in args.ids or (args.first and f!=1): continue
        torch.manual_seed(20261215)
        arr=replay(i,f,metric)
        assert all(np.isfinite(x).all() for x in arr.values())
        np.savez(cache(i,f),**arr)
        print(f"F{i} fold {f}",arr["query"].shape,flush=True)


if __name__=="__main__":
    main()
