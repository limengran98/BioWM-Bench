"""Separate sensitivity appendix for archived, verifiable prediction arrays.

This never reconstructs model outputs from weights or scalar metrics. Only the
six named source/method settings use this route. Other legacy settings remain
in the coverage table, with the reason they cannot be treated as paired draws.
"""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import diagnostics as d
import numpy as np
import torch


# Explicitly select the original H100 runs. Exclude replay/outlier directories.
LEGACY = {
    "F105": ("B_M04", "B09", "B09-h100"),
    "F106": ("B_M04", "B10", "B10-h100"),
    "F107": ("B_M04", "B11", "B11-elapsed-h100"),
    "F108": ("B_M04", "B13", "B13-h100"),
    "F219": ("E_O04", "B11", "B11-pulse-h100"),
    "F220": ("E_O04", "B13", "B13-pulse-h100"),
}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def match(actual, archived, label):
    np.testing.assert_allclose(actual, np.asarray(archived, dtype=float), rtol=1e-8,
                               atol=1e-10, equal_nan=False, err_msg=label)


def array(value):
    assert isinstance(value, torch.Tensor) and value.is_floating_point()
    x = value.detach().numpy()
    assert np.isfinite(x).all()
    return x


def m04(key, k, code, checkpoint, metrics, panel):
    from biowm import m04_population as pop
    assert checkpoint["fold"] == metrics["fold"] == k
    with np.load(d.imaging.CACHE/f"{k}.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(array(checkpoint["scale"]), saved["scale"])
        np.testing.assert_array_equal(metrics["scale"], saved["scale"])
    samples = checkpoint["samples"]
    details = metrics["scored_queries"]
    assert set(samples) == set(details) and len(samples) == len(panel.targets)
    collected = []
    examples = pop.adapter().examples(d.imaging.PATH, "A2", pop.VARIANT, "test", fold=str(k))
    for (req, ob), target, ctrl in zip(examples, panel.targets, panel.control, strict=True):
        label = req.example_id
        row = details[label]
        assert (row["well"], row["origin_minute"], row["target_minute"], row["scored_rows"]) == (
            ob.independent_unit_id, req.origin, req.targets_at[0], len(target.x))
        x = array(samples[label])
        assert x.shape == ctrl.shape
        match(target.compare(x)[0], row["scores"][code], label)
        match(target.compare(ctrl)[0], row["scores"]["persistence"], label)
        collected.append(x)
    return np.stack(collected), metrics["energy_distance"][code]


def pulse(key, k, code, checkpoint, metrics, panel):
    info, _, _ = d.pilot.read_fold(key, k)
    assert checkpoint["heldout_days"] == metrics["heldout_days"] == k
    assert list(checkpoint["features"]) == list(info["features"])
    predictions = array(checkpoint["prediction"])[None]
    assert predictions.shape == panel.control.shape
    assert metrics["negative_output_entries"] == int((predictions < 0).sum())
    order = info["support_by_query"]
    assert set(metrics["queries"]) == set(order)
    for b, clouds in zip(panel.budgets, panel.transform(predictions), strict=True):
        for q, cloud, target in zip(order, clouds, panel.targets, strict=True):
            node = metrics["queries"][q][code]["curve"][b]
            assert node["budget"] == b and node["revealed_wells"] == order[q][:b]
            match(target.compare(np.maximum(cloud, 0))[0], node["energy_distance"], f"{q}/{b}")
    return predictions, metrics["budget_auc"][code]


def references(key, k, panel):
    result = dict(control=panel.evaluate(panel.control), affine=panel.evaluate(panel.affine))
    if key == "E_O04":
        rows = table(d.pilot.REF/"transfer_O04.csv")
        for name, value in result.items():
            ref, = [r for r in rows if int(r["fold"]) == k and r["control"] == name]
            assert list(map(int, ref["budgets"].split())) == panel.budgets
            match(value["scores"][1][0], ref["auc"], name)
            match(np.asarray(value["curves"])[:, 1, 0], np.fromstring(ref["energies"], sep=" "), name)
    else:
        rows = [r for r in table(d.pilot.REF/"population_M04.csv") if int(r["unit"]) == k]
        assert {r["method"] for r in rows} == {"B09", "B10", "B11", "B13"}
        for r in rows:
            match(result["control"]["scores"][0][0], r["persistence"], r["method"])
            match(result["affine"]["scores"][0][0], r["affine"], r["method"])
    return result


def replay(fid, k, ref, panel, baselines):
    key, code, folder = LEGACY[fid]
    assert ref["code"] == code and ref["source"] == key[2:]
    root = (d.imaging.PATH.parent if key == "B_M04"
            else d.pilot.RUN/d.pilot.DATA[key])
    path = root/folder/f"{code}.fold-{k}.pt"
    metrics_path = path.with_suffix(".metrics.json")
    metrics = d.read(metrics_path)
    fit = d.read(path.parent/"fit-spec.json")
    assert fit["benchmark_sha256"] == d.sha(root/"run-spec.json")
    assert fit["seed"] == d.pilot.SEED and fit["method"] == code
    if key == "E_O04":
        assert fit["descriptors_sha256"][str(k)] == panel.manifest
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    assert checkpoint["method"] == code
    reader = m04 if key == "B_M04" else pulse
    values, original = reader(key, k, code, checkpoint, metrics, panel)
    native = int(key in d.CLIPPED)
    model = panel.evaluate(values)
    match(model["scores"][native][0], original, f"{fid} stored score")
    match(original, ref["original_model"], f"{fid} paper fold score")
    match(baselines["affine"]["scores"][native][0], ref["added_score"], fid)
    if key == "B_M04":
        match(baselines["control"]["scores"][native][0], ref["original_reference"], fid)
    else:
        match(metrics["budget_auc"]["mean"], ref["original_reference"], fid)
    audit = dict(id=fid, key=key, fold=k, method=ref["model"], code=code,
                 checkpoint=str(path.relative_to(d.pilot.RUN)), checkpoint_sha256=d.sha(path),
                 metrics_sha256=d.sha(metrics_path), manifest_sha256=panel.manifest,
                 original=float(original), replay=model["scores"][native][0],
                 raw_negative_fraction=float((values < 0).mean()), per_query_check="PASS")
    rows = []
    pred_sha = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
    for i, mode in enumerate(d.MODES):
        for j, metric in enumerate(d.METRICS):
            row = dict(key=key, task=key[0], source=key[2:], method=ref["model"], transform=mode,
                       metric=metric, native=int(native == i and j == 0), fold=k, replicate=1,
                       seed=fit["seed"] + k, n_queries=len(panel.targets),
                       budgets=" ".join(map(str, panel.budgets)), pred_sha256=pred_sha, id=fid, code=code)
            for name, score in dict(model=model, **baselines).items():
                row[name] = score["scores"][i][j]
                row[name+"_curve"] = (json.dumps([node[i][j] for node in score["curves"]])
                                      if panel.budgets else "")
            rows.append(row)
    return rows, audit


def gap(ref):
    if ref["task"] == "A2":
        if ref["source"] in ("O04", "O06") and ref["code"] in ("B09", "B10"):
            return "One archived draw per fold. Matched sensitivity analysis requires 32."
        if ref["source"] == "O03":
            return "No verified mapping of saved predictions to the matched guide groups and row draws."
        return "A full set of 32 matched latest-origin prediction draws has not been verified."
    return "No verified joint prediction arrays for the query and each support budget. Scores and weights alone are insufficient."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=d.P/"expanded"/"legacy_diag")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    refs = defaultdict(dict)
    archive = d.pilot.REF/"paired_groups.csv"
    for row in table(archive):
        if row["task"] in {"A2", "B"}:
            ident, fold = row["id"], int(row["group"])
            assert fold not in refs[ident]
            refs[ident][fold] = row
    assert len(refs) == 47 and set(LEGACY) <= set(refs)
    rows, audit, coverage, failed = [], [], [], []
    panels = {}
    for fid, folds in sorted(refs.items()):
        sample = next(iter(folds.values()))
        status = dict(id=fid, task="B" if sample["task"] == "A2" else "E", source=sample["source"],
                      method=sample["model"], setting=sample["setting"], n_folds=len(folds),
                      verified_folds=0, included=0, reason="")
        coverage.append(status)
        if fid not in LEGACY:
            status["reason"] = gap(sample)
            continue
        key, code, _ = LEGACY[fid]
        assert set(folds) == set(d.EXPECTED[key])
        pending, errors = [], []
        for k, ref in sorted(folds.items()):
            try:
                if (key, k) not in panels:
                    panel = d.make_fold(key, k)
                    panels[key, k] = panel, references(key, k, panel)
                block, entry = replay(fid, k, ref, *panels[key, k])
                pending.extend(block)
                audit.append(entry)
                status["verified_folds"] += 1
                print("verified", fid, k, entry["replay"], flush=True)
            except Exception as exc:
                # Keep an audit trail and exclude the whole setting on any
                # failure. Never retry with relaxed deserialization or checks.
                reason = f"fold {k}: {type(exc).__name__} {str(exc)[:320]}"
                errors.append(reason)
                print("excluded", fid, reason, flush=True)
        if errors:
            status["reason"] = " | ".join(errors)
            failed.append(fid)
        else:
            rows.extend(pending)
            status["included"] = 1
            status["reason"] = "Archived samples and native scores verified for every fold."
    summary = d.summarize(rows)
    for name, values in (("folds", rows), ("summary", summary), ("checks", audit), ("coverage", coverage)):
        if values:
            d.write_table(dest/f"{name}.csv", values)
        else:
            (dest/f"{name}.csv").write_text("", encoding="utf-8")
    included = sum(r["included"] for r in coverage)
    d.write_json(dest/"audit.json", dict(settings=len(refs), included=included, failed=failed,
                 folds=sum(r["native"] for r in rows), archived_table_sha256=d.sha(archive),
                 script_sha256=d.sha(Path(__file__)), diagnostics_sha256=d.sha(Path(d.__file__)),
                 torch_version=torch.__version__, projection_seed_base=d.RNG_SEED, directions=d.DIRECTIONS,
                 note="One archived fit per fold. Matched scoring only. Training budgets and implementations differ."))
    print("Included", included, "of", len(refs), "settings in the archived prediction appendix.", flush=True)
    if failed:
        raise RuntimeError(f"Verification failed for {failed}. See coverage.csv")


if __name__ == "__main__":
    main()
