"""Refit S09 paired endpoint regressions on CPU, including all 151 frames."""
import json
from dataclasses import replace
import numpy as np
import torch
from biowm import s09_paired as a
from .common import BASE, write, archive

ROOT = BASE / "runs/S09"
MODELS = {"B03":"a3-paired-b03-h100-v1", "B05":"a3-paired-b05-h100-v1", "B07":"a3-knot-b07-h100-v1"}


def run():
    torch.set_num_threads(1)
    spec = json.loads((ROOT / MODELS["B03"] / "run-spec.json").read_text())
    columns = spec["marker_columns"]
    names = [c[0] for c in columns]
    raw = [a.read_paired(*a.replicate_evidence(BASE.parent, i), columns, full_history=True)[0]
           for i in a.REPLICATES]
    assert spec["splits"] == a.S09().assignments(raw)
    rows = []
    for fold, split in spec["splits"].items():
        scores = {m:json.loads((ROOT / sub / f"fold-{fold}.metrics.json").read_text())["readout_nmae"]
                  for m, sub in MODELS.items()}
        for mode in ("binned", "all"):
            gs = [replace(g, features=a.history_features(g.features.T)) if mode == "binned"
                  else replace(g, features=np.column_stack([g.features[:, -1], g.features[:, :-1]])) for g in raw]
            train = [g for g in gs if split[g.id] == "train"]
            test, = [g for g in gs if split[g.id] == "test"]
            fit, _ = a.score_fold(train, test, names, "cpu")
            for m, key in zip(a.METHODS, ("median", "latest", mode)):
                vals = {k:v["normalized_mae"][m] for k,v in fit["markers"].items()}
                if key in scores:
                    np.testing.assert_allclose(list(vals.values()), list(scores[key].values()))
                scores[key] = vals
        rows.extend(dict(fold=fold, marker=k, **{m:s[k] for m,s in scores.items()}) for k in names)
    for r in archive():
        if r["task_id"] == "A3":
            for col, key in (("reference","median"), ("model",r["code"])):
                np.testing.assert_allclose(np.mean([d[key] for d in rows if d["fold"]==r["unit"]
                                               and r["series"] in ("主结果", "蛋白 "+d["marker"])]),
                                           float(r[col]), rtol=1e-5)
    write("s09_paired.csv", rows)


if __name__ == "__main__":
    run()
