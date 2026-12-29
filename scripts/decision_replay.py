"""Materialize per-location loss tables on H100 for two observation histories."""
import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from biowm.prefix_forecast import forecast_window
from biowm.prefix_models import load_frozen
from biowm.registry import Registry
from scripts.decision_pilot import SOURCES, digest, episodes, save, segment

OUT = Path("reports/decision_expanded")
CODES = tuple(f"B{i:02d}" for i in range(1, 9))
PANEL = ("B03", "B04", "B05")
PROTOCOL = "3c9795e5246d787704a6fc89b01a0b2ed07ab877839fd01867895216f203ce25"


def weights(base, source, method, lane):
    if method == "B01":
        path = base
    else:
        ver = 2 if (source, method) == ("S06", "B04") else 1
        path = base.parent / f"a1-{SOURCES[source]}-{method}-h100-v{ver}"
    if lane == "replay":
        path = path.with_name(path.name + "-replay")
    spec = json.loads((path / "run-spec.json").read_text())
    frozen = digest(base / "run-spec.json")
    if (digest(path / "run-spec.json") if method == "B01" else spec["baseline_protocol_sha256"]) != frozen:
        raise ValueError(f"wrong split or baseline at {path}")
    return path


def load(reg, base, source, fold, code, lane, mu, sd):
    path = weights(base, source, code, lane) / f"{code}.fold-{fold}.pt"
    ck = torch.load(path, map_location="cuda:0", weights_only=True)
    if (ck["method"],ck["fold"],ck["feature_center"],ck["feature_scale"]) != (code,fold,mu,sd):
        raise ValueError(f"checkpoint mismatch at {path}")
    model = reg.initialize_trajectory(code, observations=len(mu), actions=0, outputs=len(mu)).cuda()
    model.load_state_dict(ck["state_dict"])
    return model.eval(), digest(path)


def cde(model, window, steps):
    # Integrate dz/ds = f(z) (X[i+1] - X[i]) on each linear segment, s in [0,1].
    x = window.packed()
    z = model.initial(x[:, 0])
    values = []
    for i in range(1, x.shape[1]):
        dx = ((x[:, i] - x[:, i-1]) / steps).unsqueeze(2)
        def increment(state):
            return torch.bmm(model.field(None, state), dx).squeeze(2)
        for _ in range(steps):
            a = increment(z)
            b = increment(z + a * .5)
            c = increment(z + b * .5)
            d = increment(z + c)
            z = z + (a + 2*b + 2*c + d)/6
        if i >= window.history_length:
            values.append(model.readout(z))
    return torch.stack(values, dim=1)


def view(x, previous, now):
    if x.shape[1] != 8:
        raise ValueError("eight-frame observation buffer required")
    h = x.clone()
    if not previous:
        h[:, 3] = torch.nan
    if not now:
        h[:, 7] = torch.nan
    return h


def predict(model, code, x, frame, seed, probe):
    if code == "B08":
        np.random.seed(seed)
        torch.manual_seed(seed)
    chunks = []
    size = {"B03":2048, "B04":2048, "B05":2048, "B07":32768, "B08":8192}.get(code,8192)
    for part in x.split(size):
        window = forecast_window(part, frame)
        if code == "B07":
            points = cde(model, window, 12)
            if probe is not None and not chunks:
                sample = part[::max(1,len(part)//256)][:256]
                ref = cde(model, forecast_window(sample, frame), 24)
                delta = (points[::max(1,len(part)//256)][:256] - ref).abs()
                probe.append(dict(n=len(sample), mean=float(delta.mean()), maximum=float(delta.max())))
        else:
            points = model(window)["point"]
        chunks.append(points)
    y = torch.cat(chunks)
    if not y.isfinite().all():
        raise ValueError("non-finite forecasts")
    return y


def shard(reg, base, source, fold, lane, methods, frame, meta, x, target, sizes, mu, sd):
    key = f"{source}_{fold}_{'panel' if len(methods)>1 else methods[0]}"
    folder = OUT / lane
    folder.mkdir(exist_ok=True)
    table = folder / (key+".csv")
    info = table.with_suffix(".json")
    signature = dict(source=source, fold=fold, lane=lane, models=list(methods), protocol=PROTOCOL,
                     engine=digest(Path(__file__)), helper=digest(Path("scripts/decision_pilot.py")),
                     baseline=digest(base / "run-spec.json"), device=torch.cuda.get_device_name(),
                     torch=str(torch.__version__), cuda=torch.version.cuda)
    if info.exists() and table.exists():
        old = json.loads(info.read_text())
        if old["signature"] == signature and old["scores"] == digest(table):
            print("resume",lane,key,flush=True)
            return
    print("start",lane,key,len(x),flush=True)
    start = time.monotonic()
    seed = 20261221 + 100*int(source[1:]) + fold
    models = {}
    hashes = {}
    for code in methods:
        models[code], hashes[code] = load(reg,base,source,fold,code,lane,mu,sd)
    probe = []
    obs = target.isfinite().any((1,2))
    counts = segment(obs,sizes,"sum")
    values = {"scored":counts, "measured":segment(x[:,7].isfinite().any(1),sizes,"sum"),
              "recent":segment((x[:,6]-x[:,5]).abs().mean(1),sizes)}
    # Outcomes enter only the loss function. Ranking features are defined strictly on
    # pre-measurement views and pooled only within a single location and time.
    for previous in (1,0):
        preds = []
        for now in (0,1):
            h = view(x,previous,now)
            for code, model in models.items():
                y = predict(model,code,h,frame,seed,probe)
                if not now:
                    own = (y - h[:,6:7]).abs().mean((1,2))
                    values[f"priority_{code}_{previous}"] = segment(own,sizes)
                    if len(methods)>1:
                        preds.append(y)
                err = (y-target).abs().nanmean((1,2))
                values[f"loss_{code}_{previous}{now}"] = segment(
                    torch.where(obs,err,0.),sizes,"sum") / counts.clamp_min(1)
        if len(preds)==3:
            y = torch.stack(preds,1)
            values[f"spread_{previous}"] = segment((y-y.roll(1,1)).abs().mean((1,2,3)),sizes)
    numbers = torch.column_stack(list(values.values()))
    if not numbers.isfinite().all():
        raise ValueError("invalid aggregate")
    rows = [{**r, **dict(zip(values,v,strict=True))} for r,v in zip(meta,numbers.tolist(),strict=True)]
    save(table,rows)
    receipt = dict(signature=signature,weights=hashes,seed=seed,scores=digest(table),cde_refinement=probe,
                   cells=len(x),rows=len(rows),seconds=round(time.monotonic()-start,3))
    info.write_text(json.dumps(receipt,indent=2)+"\n")
    print("done",lane,key,receipt["seconds"],"s",flush=True)


@torch.inference_mode()
def run(args):
    if digest(OUT/"protocol.md") != PROTOCOL:
        raise ValueError("protocol changed")
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("An H100 is required")
    torch.set_num_threads(1)
    torch.manual_seed(20261221)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    reg = Registry.load()
    errors = []
    started=time.monotonic()
    for source in args.sources:
        print("load",source,torch.cuda.get_device_name(),flush=True)
        base = args.payload/"runs"/source/("a1-"+SOURCES[source]+"-v1")
        spec,groups,splits,frame = load_frozen(reg,base,args.payload/f"data/manifests/{source}.json")
        for key,split in splits.items():
            fold = int(key)
            if args.folds and fold not in args.folds:
                continue
            stats = json.loads((base/f"fold-{key}.metrics.json").read_text())
            mu,sd = stats["train_center"],stats["train_scale"]
            test = [g for g in groups if split[str(g.id)]=="test"]
            meta,raw,_,skipped = episodes(source,fold,test)
            if skipped:
                raise ValueError("check budget history before skipping rounds")
            mean,scale = (torch.tensor(a,device="cuda",dtype=torch.float64) for a in (mu,sd))
            z = ((torch.as_tensor(raw,device="cuda")-mean)/scale).float()
            sizes = torch.tensor([r["cells"] for r in meta],device="cuda")
            for name in args.methods:
                for lane in args.lanes:
                    try:
                        shard(reg,base,source,fold,lane,PANEL if name=="panel" else (name,),
                              frame,meta,z[:,:8].contiguous(),z[:,8:].contiguous(),sizes,mu,sd)
                    except Exception:
                        errors.append((source,key,name,lane))
                        traceback.print_exc()
            del z, raw
    print("finished",round(time.monotonic()-started,1),"s",errors,flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--payload",type=Path,default=Path("persistent/biowm-share/payload"))
    a.add_argument("--sources",nargs="+",default=["S06","S07","S05"],choices=list(SOURCES))
    a.add_argument("--lanes",nargs="+",default=["primary","replay"],choices=["primary","replay"])
    a.add_argument("--folds",nargs="+",type=int)
    a.add_argument("--methods",nargs="+",default=["panel","B01","B02","B06","B08","B07"])
    run(a.parse_args())
