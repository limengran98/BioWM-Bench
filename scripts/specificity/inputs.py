"""Locate frozen test partitions, independent of the numerical model runtime."""
import csv
import json
import os
from pathlib import Path
import hashlib
import numpy as np

BASE = Path(os.getenv("BIOWM_PAYLOAD","persistent/biowm-share/payload")).resolve()
SRC = BASE.parent / "runtime-source"
RUN = BASE / "runs"
OUT = Path(os.getenv("BIOWM_EFFECTS","reports/specificity"))
CACHE = Path(os.getenv("BIOWM_EFFECT_CACHE","/tmp/biowm-effects/predictions"))
ARCHIVE = Path("docs/report-figures")
BUDGETS = Path("reports/reconstruction/budget_groups.csv")


def read(path, sep=","):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=sep))


def doc(path):
    return json.loads(path.read_text())


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input checksum failed for {path}")


def rows():
    lane=os.getenv("BIOWM_EFFECT_LANE","primary")
    if lane not in ("primary","replay"):raise ValueError(lane)
    cases = {}
    for r in read(ARCHIVE/"atlas_fold_source_data.tsv", "\t"):
        if "F212" <= r["id"] <= "F234" and r["series"]=="主结果":
            i, f = int(r["id"][1:]),int(r["unit"])
            path = Path(r[lane+"_path"]).as_posix().split("payload/runs/")[1]
            metric = RUN/path
            assert (i,f) not in cases and metric.is_file()
            cases[i,f] = metric
    assert len(cases)==134
    return cases


def checkpoint(metric):
    return metric.with_name(metric.name.replace(".metrics.json",".pt"))


def npz(p):
    with np.load(p,allow_pickle=False) as z:
        return dict(z)


def pooled(root, f, s=2):
    spec = doc(root/"run-spec.json")["folds"][str(f)]
    if root.parent.name=="O03":
        hashes = {f"fold-{f}.{k}.npz":v for k,v in spec["matrices"].items()}
    else:
        hashes = doc(root/f"dataset-fold-{f}.json")["matrix_sha256"]
    def get(role):
        p=root/f"fold-{f}.{role}.npz"
        verify(p,hashes[p.name])
        return npz(p)
    parts = ["query"]+[f"support-{i+1}" for i in range(s)]
    return spec, get("fit"), {k:get(k+"-inputs") for k in parts}, {k:get(k+"-truth")["expression"] for k in parts}


def tahoe(metric, f):
    ptr=doc(metric.parent/f"fold-{f}.json")
    root=Path(ptr["reference_fold_inputs"])
    vehicle=Path(ptr["fit_vehicle_matrix"])
    verify(root/"run-spec.json",ptr["reference_fold_sha256"])
    spec=doc(root/"run-spec.json")
    verify(root/"inputs.npz",spec["input_sha256"])
    verify(vehicle,ptr["fit_vehicle_sha256"])
    assert spec["query_plate"]==ptr["plate"] and spec["query_plate"] != spec["support_plate"]
    arr=npz(root/"inputs.npz")
    data={k:np.stack([arr[f"{i}_{k}"] for i in range(len(spec["groups"]))])
          for k in ["query","support","fit","query_controls","support_controls"]}
    data["vehicle"]=npz(vehicle)["vehicle"]
    return spec,data


def donors(root,f):
    spec=doc(root/"run-spec.json")
    fold,=[x for x in spec["folds"] if int(x["fold"])==f]
    def get(role):
        p=root/f"fold-{f}.{role}.npz"
        verify(p,fold["matrix_sha256"][role])
        return npz(p)["expression"]
    return spec,get("fit"),get("test")


def cache(i,f):
    return CACHE/f"F{i}.{f}.npz"
