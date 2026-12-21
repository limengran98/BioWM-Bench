"""Re-evaluate five archived population panels, without fitting any model.

Run 'replay B09', 'replay B10', 'replay B11', 'replay B13' in separate
base, base, cpa and state RUN_BIOWM.sh processes. Then run 'collect' in
base. The latter rechecks saved values on CPU before producing any tables.
O03 uses one draw per guide. O04/O06 B09/B10 use only the first draw, as
archived, and receive a separate matched comparison with new methods.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import os
from pathlib import Path
import sys
import traceback


def runtime_paths(code):
    # Match scripts/run_o06_h100.sh before importing torch, numpy or scipy.
    project = Path(__file__).resolve().parents[3]
    storage = project/"persistent/biowm-share"
    src = storage/"runtime-source"
    cache = storage/"runtime-cache"
    overlay = storage/"runtime-overlays"
    if code == "B09":
        paths = [src/code/"ba55e8ddecfb74874047517952ab799326b4126d", overlay/"trajectory"]
    elif code == "B10":
        paths = [src/code/"4e79ada3ce96feeb3f51ba02c7d999e095eaf7e8",
                 overlay/"mioflow", overlay/"trajectory"]
    elif code == "B11":
        runtime = Path(os.environ.get("BIOWM_RUNTIME_ROOT", Path(sys.executable).parents[2]))
        digest = (cache/"cpa-h100/o10-recovery-site.tar.gz.sha256").read_text().split()[0]
        assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
        paths = [cache/"cpa-h100/cuda-site", runtime/f"cpa-h100-recovery-{digest}/site"]
        os.environ.setdefault("NUMBA_CACHE_DIR", str(cache/"cpa-h100/numba"))
    else:
        paths = [cache/"state-h100/cuda-site", src/code/"9bbfe78a434a55205e4de834e1ea99f85f7a3add/src"]
    sys.path[:0] = [str(p) for p in paths if p.is_dir()]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


if __name__ == "__main__" and sys.argv[1:2] == ["replay"] and len(sys.argv) > 2:
    runtime_paths(sys.argv[2])

import diagnostics as d
import numpy as np
import torch

SOURCES = ("O01", "O02", "O03", "O04", "O06")
CODES = ("B09", "B10", "B11", "B13")
ROOT = d.pilot.RUN
REF = d.pilot.REF
PILOTS = ROOT.parent/"pilot-runs"
DEST = d.P/"expanded/legacy_population"
SCRIPT = Path(__file__)
SEED = d.pilot.SEED


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def match(actual, expected, label):
    np.testing.assert_allclose(actual, np.asarray(expected, dtype=float), equal_nan=False,
                               rtol=1e-8, atol=1e-10, err_msg=label)


def draws(source, code):
    return 1 if source == "O03" or (source in ("O04", "O06") and code in ("B09", "B10")) else 32


def files(source, code, k):
    if source == "O03":
        root = d.guide.DATA
        folder = "B11-elapsed-h100" if code == "B11" else f"{code}-h100"
    else:
        root = ROOT/d.pilot.DATA["B_"+source]
        if source in ("O01", "O02"):
            folder = {"B11": "B11-elapsed-h100", "B13": "B13-time-h100"}.get(code, code)
        else:
            folder = f"{code}-time-h100" if source == "O04" else f"{code}-h100"
    return root, root/folder/f"{code}.fold-{k}.pt"


def tensor(t):
    assert isinstance(t, torch.Tensor) and t.is_floating_point()
    x = t.detach().cpu().numpy()
    assert np.isfinite(x).all()
    return x


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def provenance(source, code, k):
    """Verify the exact checkpoint and the original matched-origin audit."""
    root, path = files(source, code, k)
    small = source in ("O01", "O02")
    sub = "forecast-information-v1/A2" if small else "a2-o04-o06-matched-origins-v1"
    origin = PILOTS/sub/code/"primary"
    spec = d.read(origin/"run-spec.json")
    assert (spec["task"], spec["method"], spec["draws_per_fold"]) == ("A2", code, 32)
    assert spec["protocol_hashes"][source] == d.sha(root/"run-spec.json")
    scripts = d.pilot.PROJECT/"scripts"
    name = "compare_a2_matched_origins.py"
    hashes = spec["source_code_sha256"]
    hashes = {name: hashes} if small else hashes
    assert name in hashes and all(d.sha(scripts/n) == h for n, h in hashes.items())
    report = origin/f"{source}.fold-{k}.metrics.json"
    record = d.read(report)
    digest = d.sha(path)
    assert digest == record.get("checkpoint_sha256", record.get("archive_checkpoint_sha256"))
    assert (record["target_minute"], record["scored_cells"]) == (k, 256)
    latest = [r for r in record["draws"] if r["anchor"] == "latest"]
    assert [r["seed"] for r in latest] == list(range(SEED+k, SEED+k+32))
    meta = dict(source=source, code=code, fold=k, checkpoint_sha256=digest,
                native_sha256=d.sha(path.with_suffix(".metrics.json")), matched_sha256=d.sha(report),
                matched_spec_sha256=d.sha(origin/"run-spec.json"), protocol_sha256=spec["protocol_hashes"][source])
    return meta, latest, record, d.read(origin/"runtime-lock.json")


def check_latest(panel, k, predictions, latest, record, minute):
    assert panel.control.shape == predictions.shape and len(latest) == len(predictions) == 32
    assert all(r["anchor_minute"] == minute for r in latest)
    errors = []
    for name, x in (("model", predictions), ("persistence", panel.control)):
        scores = [t.compare(y)[0] for t, y in zip(panel.targets, x, strict=True)]
        expected = [r[name] for r in latest]
        match(scores, expected, f"{k} latest {name} draws")
        match(np.mean(scores), record["anchor_means"]["latest"][name], f"{k} latest {name} mean")
        errors.append(float(np.max(np.abs(np.subtract(scores, expected)))))
    return max(errors)


@torch.inference_mode()
def regenerate(source, code, k, device, lock):
    from scripts.compare_a2_matched_origins import make_predictor, original_indices
    from scripts.compare_o04_o06_a2_origins import sampled_cells
    key = "B_"+source
    meta, latest, record, original_lock = provenance(source, code, k)
    _, path = files(source, code, k)
    ckpt = load(path)
    assert (ckpt["method"], ckpt["target_minute"]) == (code, k)
    native = d.read(path.with_suffix(".metrics.json"))
    panel = d.make_fold(key, k)
    archived = tensor(ckpt["prediction_sample"])
    assert archived.shape == panel.targets[0].x.shape
    restored = panel.targets[0].compare(archived)[0]
    match(restored, native["energy_distance"][code], f"{key} archived sample")
    if "archived_prediction_score" in record:
        match(restored, record["archived_prediction_score"], f"{key} archived reference")
    info, read, manifest = d.pilot.read_fold(key, k)
    times, train = info["train_minutes"], read("fit")
    assert times[0] == 0 and times[-1] < k
    first, last = train["t0"], train[f"t{times[-1]}"]
    seed = SEED+k
    n, genes = archived.shape
    model = make_predictor(code, genes, ckpt["state_dict"], device)
    small = source in ("O01", "O02")

    def forecast(x, original, s):
        if small:
            clock = torch.tensor([*(times if original else times[-1:]), k], dtype=torch.float32,
                                 device=device) / 60
        else:
            unit = 1440 if source == "O04" and code == "B11" else 60
            clock = torch.tensor([0 if original else times[-1]/unit, k/unit],
                                 dtype=torch.float32, device=device)
        return tensor(model(torch.as_tensor(x, device=device), clock, s))

    if code != "B09":
        origin = (first[original_indices(code, seed, times, len(first), n)] if small or code == "B13"
                  else sampled_cells(first, n, seed, source))
        np.testing.assert_allclose(forecast(origin, True, seed), archived, rtol=4e-4, atol=3e-4)
    predictions = []
    for x, item in zip(panel.control, latest, strict=True):
        np.testing.assert_array_equal(x, sampled_cells(last, n, item["seed"], source))
        predictions.append(forecast(x, False, item["seed"]))
    pred = np.stack(predictions)
    error = check_latest(panel, k, pred, latest, record, times[-1])
    out = DEST/"cache"/code/source/str(k)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out/"pred.partial.npy"
    np.save(tmp, pred, allow_pickle=False)
    tmp.replace(out/"pred.npy")
    d.write_json(out/"run.json", dict(provenance=meta, manifest_sha256=manifest, original_score=restored,
                 pred_sha256=d.sha(out/"pred.npy"), max_draw_error=error, runtime=lock,
                 runtime_matches_archive=lock == original_lock, script_sha256=d.sha(SCRIPT)))
    print("verified", source, code, k, "32 latest draws, max energy error", error, flush=True)


def replay(code):
    from scripts.compare_a2_matched_origins import runtime
    device, lock = runtime(code)
    failures = []
    for source in SOURCES:
        if draws(source, code) != 32:
            continue
        for k in d.EXPECTED["B_"+source]:
            try:
                regenerate(source, code, k, device, lock)
            except Exception:
                traceback.print_exc()
                failures.append((source, k))
    if failures:
        raise RuntimeError(f"Unverified {code} folds: {failures}")


def archived(source, code, k, panel):
    root, path = files(source, code, k)
    fit = d.read(path.parent/"fit-spec.json")
    assert fit["method"] == code and fit["seed"] == SEED
    assert fit.get("benchmark_sha256", fit.get("benchmark_spec_sha256")) == d.sha(root/"run-spec.json")
    metrics = d.read(path.with_suffix(".metrics.json"))
    ckpt = load(path)
    if source == "O03":
        spec = d.read(root/"run-spec.json")
        assert ckpt["fold"] == metrics["fold"] == k == metrics["fit_replicate"] == 3-metrics["query_replicate"]
        groups = spec["groups"]
        assert ckpt["groups"] == groups and ckpt["selected_gene_ids"] == spec["folds"][str(k)]["selected_gene_ids"]
        samples, scores = ckpt["predictions"], metrics["per_guide_target"]
        assert set(samples) == set(scores) == set(groups)
        pred = np.stack([tensor(samples[g]) for g in groups])
        for g, y, src, target in zip(groups, pred, panel.control, panel.targets, strict=True):
            row = scores[g]
            assert (row["origin_hour"], row["target_hour"], row["predicted_cells"], row["scored_truth_cells"]) == (
                6, 18, len(y), len(target.x))
            match(target.compare(y)[0], row["energy_distance"][code], g)
            match(target.compare(src)[0], row["energy_distance"]["persistence"], g)
    else:
        info, _, manifest = d.pilot.read_fold("B_"+source, k)
        assert fit["descriptors_sha256"][str(k)] == manifest
        assert ckpt["method"] == code and ckpt["target_minute"] == k == metrics["target_minute"]
        assert list(ckpt["features"]) == info["selected_gene_ids"]
        assert metrics["initial_minute"] == max(info["train_minutes"]) and metrics["scored_cells"] == 256
        pred = tensor(ckpt["prediction_sample"])[None]
    assert pred.shape == panel.control.shape
    for name, sample in ((code, pred), ("persistence", panel.control)):
        if name == "persistence" and source == "O06" and code == "B10":
            continue  # The common O06 reference is recorded in B09 and paired_groups.csv.
        match(panel.evaluate(sample)["scores"][0][0], metrics["energy_distance"][name], source+"/"+name)
    return pred


def first_draw(panel):
    return d.Fold(panel.manifest, [panel.targets[0].x], panel.control[:1], panel.affine[:1], lambda p: [p])


def scored(key, k, name, rep, seed, panel, pred, baselines, count, fid, code):
    values = dict(model=panel.evaluate(pred), **baselines)
    digest = hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest()
    rows = []
    for i, mode in enumerate(d.MODES):
        for j, metric in enumerate(d.METRICS):
            row = dict(key=key, task="B", source=key[2:], method=name, transform=mode,
                       metric=metric, native=int(i == j == 0), fold=k, replicate=rep, seed=seed,
                       n_queries=len(panel.targets), budgets="", pred_sha256=digest, id=fid, code=code,
                       origin_draws=count)
            for label, result in values.items():
                row[label], row[label+"_curve"] = result["scores"][i][j], ""
            rows.append(row)
    return rows


def verify_fold(ref, cache):
    source, code, k = ref["source"], ref["code"], int(ref["group"])
    key, count = "B_"+source, draws(source, code)
    if (key, k, count) not in cache:
        panel = d.make_fold(key, k)
        if count == 1 and source != "O03":
            panel = first_draw(panel)
        cache[key, k, count] = panel, dict(control=panel.evaluate(panel.control), affine=panel.evaluate(panel.affine))
    panel, baselines = cache[key, k, count]
    _, path = files(source, code, k)
    error, runtime_match, origin_sha = "", "", ""
    if count == 1:
        pred = archived(source, code, k, panel)
    else:
        out = DEST/"cache"/code/source/str(k)
        run = d.read(out/"run.json")
        meta, latest, record, original_lock = provenance(source, code, k)
        assert run["provenance"] == meta and run["manifest_sha256"] == panel.manifest
        assert run["pred_sha256"] == d.sha(out/"pred.npy")
        pred = np.load(out/"pred.npy", allow_pickle=False)
        info, _, _ = d.pilot.read_fold(key, k)
        error = check_latest(panel, k, pred, latest, record, max(info["train_minutes"]))
        runtime_match, origin_sha = run["runtime"] == original_lock, meta["matched_sha256"]
    rows = scored(key, k, ref["model"], 1, SEED+k, panel, pred, baselines, count, ref["id"], code)
    original = rows[0]
    baseline, = [r for r in table(REF/f"population_{source}.csv") if int(r["unit"]) == k and r["method"] == code]
    assert int(baseline["draws"]) == count
    for label, field in (("model", "original_model"), ("control", "original_reference"), ("affine", "added_score")):
        match(original[label], ref[field], ref["id"]+"/"+label)
    match(original["control"], baseline["persistence"], "persistence")
    match(original["affine"], baseline["affine"], "affine")
    return rows, dict(id=ref["id"], key=key, code=code, method=ref["model"], fold=k, origin_draws=count,
                      original=float(ref["original_model"]), replay=original["model"],
                      raw_negative_fraction=float((pred < 0).mean()), checkpoint_sha256=d.sha(path),
                      original_metrics_sha256=d.sha(path.with_suffix(".metrics.json")), matched_metrics_sha256=origin_sha,
                      manifest_sha256=panel.manifest, max_draw_error=error, runtime_matches_archive=runtime_match,
                      per_query_check="PASS")


def new_single_draws(cache):
    rows = []
    for source in ("O04", "O06"):
        key = "B_"+source
        for k in d.EXPECTED[key]:
            if (key, k, 1) not in cache:
                continue
            panel, baselines = cache[key, k, 1]
            for base, rep, run, score in d.records(key, k):
                assert run["manifest_sha256"] == panel.manifest
                pred = np.load(base/"pred.npy", allow_pickle=False)
                assert pred.shape == (32, *panel.control.shape[1:])
                block = scored(key, k, run["method"], rep, run["seed"], panel, pred[:1], baselines, 1, "", "")
                for name, field in (("model", "model"), ("control", "persistence"), ("affine", "affine")):
                    match(block[0][name], score["draws"][field][0], f"{base} first draw {name}")
                rows.extend(block)
    return rows


def collect():
    DEST.mkdir(exist_ok=True, parents=True)
    settings = defaultdict(list)
    for ref in table(REF/"paired_groups.csv"):
        if ref["task"] == "A2" and ref["source"] in SOURCES:
            settings[ref["id"]].append(ref)
    assert set(settings) == {f"F{i}" for i in range(109, 129)}
    rows, audit, coverage, failures, cache = [], [], [], [], {}
    for fid, refs in sorted(settings.items()):
        source, code = refs[0]["source"], refs[0]["code"]
        assert code in CODES and all((r["source"], r["code"]) == (source, code) for r in refs)
        assert sorted(int(r["group"]) for r in refs) == d.EXPECTED["B_"+source]
        pending, errors = [], []
        for ref in refs:
            try:
                block, entry = verify_fold(ref, cache)
                audit.append(entry)
                pending.extend(block)
                print("verified", fid, entry["fold"], entry["replay"], flush=True)
            except Exception as exc:
                traceback.print_exc()
                errors.append(f'fold {ref["group"]}: {type(exc).__name__} {str(exc)[:280]}')
        if errors:
            failures.append(fid)
        else:
            rows.extend(pending)
        coverage.append(dict(id=fid, source=source, method=refs[0]["model"], code=code,
                             origin_draws=draws(source, code), included=int(not errors),
                             verified_folds=len(refs)-len(errors), n_folds=len(refs),
                             reason=" | ".join(errors) if errors else "All native scores and controls verified."))
    for name, data in (("coverage", coverage), ("checks", audit), ("folds", rows), ("summary", d.summarize(rows))):
        if data:
            d.write_table(DEST/f"{name}.csv", data)
        else:
            (DEST/f"{name}.csv").write_text("", encoding="utf-8")
    single = [r for r in rows if r["source"] in ("O04", "O06") and r["origin_draws"] == 1]
    single.extend(new_single_draws(cache))
    for name, data in (("one_draw_folds", single), ("one_draw_summary", d.summarize(single))):
        if data:
            d.write_table(DEST/f"{name}.csv", data)
        else:
            (DEST/f"{name}.csv").write_text("", encoding="utf-8")
    d.write_json(DEST/"audit.json", dict(settings=len(settings), included=len(settings)-len(failures),
                 failures=failures, folds=sum(r["native"] for r in rows), script_sha256=d.sha(SCRIPT),
                 diagnostics_sha256=d.sha(Path(d.__file__)), reference_sha256=d.sha(REF/"paired_groups.csv"),
                 projection_seed_base=d.RNG_SEED, directions=d.DIRECTIONS,
                 note="One archived fit per fold. Use the one_draw tables for O04/O06 B09 and B10."))
    if failures:
        raise RuntimeError(f"Some settings excluded: {failures}. See coverage.csv")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["replay", "collect"])
    parser.add_argument("code", nargs="?", choices=CODES)
    args = parser.parse_args()
    if bool(args.code) != (args.action == "replay"):
        parser.error("Provide a method code for replay only.")
    if args.action == "replay":
        replay(args.code)
    else:
        collect()
