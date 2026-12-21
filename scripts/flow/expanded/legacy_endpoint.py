"""Replay frozen endpoint weights on their original inputs. No fitting.

Use legacy_endpoint.sh to run the two native CUDA workers then the independent
CPU verifier. All query scores at every budget, fold AUCs and paper fold
entries must match before a complete setting is admitted to the diagnostics.
"""
import argparse
import csv
import json
from pathlib import Path
import traceback

import numpy as np
import diagnostics as d


JOBS = {
    "F227": ("E_O08", "B11", "O08/b-combinations-v1/B11-controlled-h100"),
    "F228": ("E_O08", "B13", "O08/b-combinations-v1/B13-combination-h100"),
    "F229": ("E_O09all", "B11", "O09/b11-cpa-all-eligible-plate-v1"),
    "F230": ("E_O09known", "B11", "O09/b11-cpa-known-plate-v1"),
    "F231": ("E_O09all", "B13", "O09/b13-state-all-eligible-plate-v1"),
    "F232": ("E_O09known", "B13", "O09/b13-state-known-plate-v1"),
    "F233": ("E_O10", "B11", "O10/b-controlled-donor-v1/B11-donor-h100"),
    "F234": ("E_O10", "B13", "O10/b-controlled-donor-v1/B13-h100"),
}
RTOL, ATOL = 1e-8, 1e-10


def bind(fid, k):
    key, code, folder = JOBS[fid]
    root = d.pilot.RUN / folder
    path = root / f"{code}.fold-{k}.pt"
    plan = d.read(root / "fit-spec.json")
    lock = d.read(root / "runtime-lock.json")
    version = lock.get("packages", lock)["torch"]
    assert lock["device"] == "cuda" and plan.get("method", code) == code
    if key in d.plates.SETS:
        metadata = d.read(root / "run-spec.json")
        assert metadata["method"] == code and metadata["variant"] == d.plates.SETS[key][1]
        assert metadata["method_inputs_sha256"] == plan["input_spec_sha256"]
        manifest = root / f"fold-{k}.json"
    else:
        manifest = root.parent / f"dataset-fold-{k}.json"
        tag = ("source_spec_sha256" if fid == "F227" else
               "input_spec_sha256" if fid == "F234" else "benchmark_sha256")
        assert plan[tag] == d.sha(root.parent / "run-spec.json")
    seed = 20261123 if key == "E_O10" else 20261122
    assert plan.get("seed", seed) == seed
    revision = plan.get("upstream_revision", plan.get("native_source_revision", plan.get("recipe", {}).get("revision")))
    return dict(id=fid, key=key, fold=k, code=code, seed=seed+k, revision=revision, torch=version,
                checkpoint=str(path.relative_to(d.pilot.RUN)), checkpoint_sha256=d.sha(path),
                metrics_sha256=d.sha(path.with_suffix(".metrics.json")), manifest_sha256=d.sha(manifest),
                fit_spec_sha256=d.sha(root/"fit-spec.json"), runtime_sha256=d.sha(root/"runtime-lock.json"),
                runner_sha256=d.sha(Path(__file__)), diagnostics_sha256=d.sha(Path(d.__file__)))


def plate_arrays(key, k):
    _, spec, _, load = d.plates.files(key, k)
    return spec, load("query_controls", "support_controls")


def state_predict(info, checkpoint, device):
    import torch
    import state
    from biowm import o10_benchmark as donor
    from biowm.o08_state import transform
    key, k = info["key"], info["fold"]
    assert donor.STATE_REVISION == info["revision"] and donor.STATE_REVISION in Path(state.__file__).parts

    def restore(genes, n):
        model = donor.make_state_model(genes, 32, n, device)
        model.load_state_dict(checkpoint if key in d.plates.SETS else checkpoint["state_dict"], strict=True)
        return model.eval()

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    if key == "E_O08":
        _, vocab, panels, _, _ = d.combo.data(k)
        detail = d.read(d.combo.DATA/"run-spec.json")["folds"][str(k)]
        assert (checkpoint["method"], checkpoint["fold"]) == ("B13", k)
        assert checkpoint["feature_ids"] == detail["features"]
        assert checkpoint["constituent_codes"] == {v: i for i, v in enumerate(vocab)}
        model = restore(len(detail["features"]), len(vocab))
        results = []
        for panel in panels:
            y = np.empty_like(panel["controls"], dtype=np.float32)
            for arm in sorted(set(panel["conditions"])):
                idx = panel["conditions"] == arm
                cells = tensor(panel["controls"][idx]).reshape(-1, 32, y.shape[-1])
                codes = tensor(d.combo.encode([arm], vocab)).expand(len(cells), -1)
                with torch.inference_mode():
                    y[idx] = transform(model, cells, codes).reshape(-1, y.shape[-1]).cpu().numpy()
            results.append(y)
        return np.concatenate(results)
    if key in d.plates.SETS:
        spec, controls = plate_arrays(key, k)
        labels = [json.dumps(g["condition"], sort_keys=True) for g in spec["groups"]]
        vocab = {label: i for i, label in enumerate(sorted(set(labels)))}
        model = restore(len(spec["genes"]), len(vocab))
        codes = torch.eye(len(vocab), device=device)[[vocab[label] for label in labels]]
        with torch.inference_mode():
            return np.stack([transform(model, tensor(x), codes).cpu().numpy() for x in controls], 1)
    spec, fold, load, _ = d.donors.data(k)
    assert checkpoint["fold_spec"] == fold and checkpoint["gene_ids"] == fold["features"]
    assert checkpoint["condition_labels"] == spec["conditions"]
    controls = load("test")[:, 0].copy()
    n, cells, genes = len(spec["conditions"]), *controls.shape[1:]
    model = restore(genes, n)
    vectors = torch.eye(n, device=device).unsqueeze(1).expand(-1, cells, -1)
    results = []
    for x in controls:
        initial = tensor(x).unsqueeze(0)
        with torch.inference_mode():
            batches = []
            for batch in torch.arange(n).split(donor.BATCH):
                raw = model({"ctrl_cell_emb": initial.expand(len(batch), -1, -1),
                             "pert_emb": vectors[batch.to(device)]})
                batches.append(raw.reshape(-1, cells, genes).cpu().numpy())
            results.append(np.concatenate(batches))
    return np.stack(results)


def cpa_inputs(info):
    """Rebuild the original AnnData registration from training/validation rows."""
    import pandas as pd
    key, k = info["key"], info["fold"]
    if key == "E_O08":
        fit, _, panels, _, _ = d.combo.data(k)
        features = d.read(d.combo.DATA/"run-spec.json")["folds"][str(k)]["features"]
        labels, wells = fit["conditions"], fit["wells"]
        val = [sorted(set(wells[labels == v]))[-1] for v in sorted(set(labels))]
        values = fit["expression"]
        data = dict(condition=labels, dose=["0.0" if v == "DMSO" else "+".join(["1.0"]*len(v.split("+")))
                                            for v in labels],
                    split=np.where(np.isin(wells, val), "validation", "train"))
        controls = [(p["controls"], p["conditions"]) for p in panels]
        control, size = "DMSO", 2
    elif key in d.plates.SETS:
        from biowm import o09_b11 as b
        spec, xs = plate_arrays(key, k)
        panel = d.plates.SETS[key][0]
        base = d.pilot.RUN.parent/"pilot-runs"/"O09"
        ref = base/("b-known-condition-plate-folds-v1" if panel == "known"
                    else "b-known-condition-plate-all-eligible-v1")
        state, root = base/f"b13-state-{panel}-plate-v1", base/f"b11-cpa-{panel}-plate-v1"
        contract, fit, proof = b.evidence(ref, state, root)
        setup, archive, vehicle, val, measured = b.load_fold(ref, state, root, f"plate{k}", contract, fit, proof)
        assert spec == setup
        with (np.load(archive, allow_pickle=False) as z, np.load(vehicle, allow_pickle=False) as f,
              np.load(measured, allow_pickle=False) as m):
            values, obs, groups, _ = b.prepare_training(spec, val, z, f["vehicle"], m["treated"], m["vehicle"])
        controls = [(x, np.repeat(groups, x.shape[1])) for x in xs]
        return values, obs, list(map(str, spec["genes"])), b.CONTROL, 1, controls
    else:
        spec, fold, load, _ = d.donors.data(k)
        x, features, labels = load("fit"), fold["features"], spec["conditions"]
        donors, n, cells, width = x.shape
        control, size = "PBS", 1
        doses = np.where(np.asarray(labels) == control, "0.0", "1.0")
        data = dict(condition=np.tile(np.repeat(labels, cells), donors), dose=np.tile(np.repeat(doses, cells), donors),
                    split=np.repeat(["train"]*(donors-1) + ["validation"], n*cells))
        values = x.reshape(-1, width)
        controls = [(ctrl, labels) for ctrl in load("test")[:, 0].copy()]
    obs = pd.DataFrame(data, index=[f"cell-{i}" for i in range(len(values))])
    return values, obs, features, control, size, controls


def cpa_predict(info, checkpoint, device):
    import pandas as pd
    import torch
    from anndata import AnnData
    from biowm.o08_cpa import upstream, FIT, REVISION
    from biowm.population_cpa import SOURCE
    assert info["revision"] == REVISION
    cpa, keys = upstream(SOURCE)
    key = info["key"]
    values, obs, features, control, size, controls = cpa_inputs(info)
    if key not in d.plates.SETS:
        assert (checkpoint["method"], checkpoint["fold"]) == ("B11", info["fold"])
    assert checkpoint["feature_ids"] == features
    adata = AnnData(X=values.astype(np.float32, copy=False), obs=obs, var=pd.DataFrame(index=features))
    cpa.pert_encoder = cpa.covars_encoder = cpa.pert_smiles_map = None
    cpa.setup_anndata(adata, perturbation_key="condition", control_group=control, dosage_key="dose",
                      is_count_data=False, categorical_covariate_keys=[], max_comb_len=size)
    schedule = ("epochs", "batch_size", "n_epochs_pretrain_ae", "n_epochs_adv_warmup")
    model = cpa(adata, split_key="split", valid_split="validation", use_rdkit_embeddings=False, seed=info["seed"],
                **{name: value for name, value in FIT.items() if name not in schedule})
    assert model.pert_encoder == checkpoint["perturbation_codes" if key == "E_O10" else "perturbation_order"]
    model.module.load_state_dict(checkpoint["state_dict"], strict=True)
    model.module.to(device).eval()
    if key == "E_O10":
        from biowm.o10_cpa import forecast
        return np.stack([forecast(model, keys, x, labels, device) for x, labels in controls])

    def forecast(x, labels):
        references = torch.as_tensor(x.reshape(-1, x.shape[-1]), dtype=torch.float32, device=device)
        pert_ids = torch.tensor([[model.pert_encoder[drug] for drug in label.split("+")] for label in labels],
                                dtype=torch.long, device=device)
        assert pert_ids.shape == (len(references), size)
        indices = torch.from_numpy(np.unique(labels, return_inverse=True)[1]).unsqueeze(1).to(device)
        with torch.inference_mode():
            batches = []
            for row in torch.arange(len(references), device=device).split(FIT["batch_size"]):
                tensors = {keys.X_KEY: references[row], keys.PERTURBATION_KEY: indices[row],
                           keys.PERTURBATIONS: pert_ids[row],
                           keys.PERTURBATIONS_DOSAGES: torch.ones_like(pert_ids[row], dtype=torch.float32)}
                batches.append(model.module.get_expression(tensors, n_samples=1)["px"].cpu().numpy())
        return np.concatenate(batches).reshape(x.shape)

    results = [forecast(x, labels) for x, labels in controls]
    return np.concatenate(results) if key == "E_O08" else np.stack(results, 1)


def infer(info, out):
    import torch
    from importlib.metadata import version
    assert torch.__version__ == info["torch"], (torch.__version__, info["torch"])
    path = d.pilot.RUN/info["checkpoint"]
    lock = d.read(path.parent/"runtime-lock.json")
    versions = lock.get("packages", lock)
    for package in ("numpy", "scipy", "transformers" if info["code"] == "B13" else "scvi-tools"):
        if package in versions:
            assert version(package) == versions[package], (package, version(package), versions[package])
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(info["seed"])
    weights = torch.load(path, map_location="cpu", weights_only=True)
    predict = state_predict if info["code"] == "B13" else cpa_predict
    y = predict(info, weights, device)
    assert np.isfinite(y).all() and y.dtype == np.float32
    tmp = out/"partial.npy"
    np.save(tmp, y, allow_pickle=False)
    tmp.replace(out/"pred.npy")
    d.write_json(out/"run.json", dict(bindings=info, pred_sha256=d.sha(out/"pred.npy"),
                 gpu=torch.cuda.get_device_name(0), status="predicted"))


def worker(method, dest, force):
    failed = []
    for fid, (key, code, _) in JOBS.items():
        if method != code:
            continue
        for k in d.EXPECTED[key]:
            out = dest/"cache"/fid/str(k)
            out.mkdir(exist_ok=True, parents=True)
            try:
                info = bind(fid, k)
                if not force and (out/"run.json").exists() and (out/"pred.npy").exists():
                    record = d.read(out/"run.json")
                    if record.get("bindings") == info and record["pred_sha256"] == d.sha(out/"pred.npy"):
                        print("cached", fid, k, flush=True)
                        continue
                infer(info, out)
                print("predicted", fid, k, flush=True)
            except Exception as exc:
                traceback.print_exc()
                failed.append((fid, k))
                d.write_json(out/"run.json", dict(status="failed", reason=f"{type(exc).__name__}: {str(exc)[:600]}"))
    if failed:
        raise RuntimeError(f"Native inference failures: {failed}")


def archived(key, k, code, metrics, budgets):
    """Return the archived per-query and macro curves in the frozen order."""
    if key == "E_O08":
        _, _, panels, _, _ = d.combo.data(k)
        arms = sorted(set(panels[0]["conditions"]))
        assert set(metrics["query_arms"]) == set(arms) and metrics["fold"] == k
        item = metrics["scores"][code]
        points = item["budgets"]
        assert all(set(p["energy_distance_by_arm"]) == set(arms) for p in points)
        queries = [[p["energy_distance_by_arm"][g] for g in arms] for p in points]
        curve = [p["energy_distance"] for p in points]
        auc = item["budget_auc"]
    elif key in d.plates.SETS:
        points = metrics["points"]
        queries = [p["group_scores"] for p in points]
        curve = [p["query_macro_energy"] for p in points]
        auc = metrics["budget_auc"]
    else:
        spec, fold, _, _ = d.donors.data(k)
        donors = fold["query_donors"]
        assert set(metrics["donors"]) == set(donors)
        labels = [spec["conditions"][i] for i in spec["query_condition_indices"]]
        curves = [metrics["donors"][g][code]["curve"] for g in donors]
        assert all([p["budget"] for p in line] == list(budgets) for line in curves)
        assert all(set(p["query_conditions"]) == set(labels) for line in curves for p in line)
        points = curves[0]
        queries = [[line[i]["query_conditions"][q] for line in curves for q in labels]
                   for i in range(len(budgets))]
        curve = np.mean([[p["score"] for p in line] for line in curves], axis=0)
        auc = metrics["mean_budget_auc"][code]
    assert [p["budget"] for p in points] == list(budgets)
    return np.asarray(queries), np.asarray(curve), float(auc)


def match(actual, expected, label):
    np.testing.assert_allclose(actual, np.asarray(expected, dtype=float), rtol=RTOL, atol=ATOL,
                               equal_nan=False, err_msg=label)


def verify_one(dest, fid, k, ref):
    key, code, _ = JOBS[fid]
    assert (ref["code"], ref["source"], ref["task"]) == (code, key[2:5], "B")
    out = dest/"cache"/fid/str(k)
    run = d.read(out/"run.json")
    if run["status"] != "predicted":
        raise ValueError(run["reason"])
    info = bind(fid, k)
    assert run["bindings"] == info and run["pred_sha256"] == d.sha(out/"pred.npy")
    y = np.load(out/"pred.npy", allow_pickle=False)
    panel = d.make_fold(key, k)
    assert y.shape == panel.control.shape and np.isfinite(y).all()
    assert info["manifest_sha256"] == panel.manifest
    metrics = d.read((d.pilot.RUN/info["checkpoint"]).with_suffix(".metrics.json"))
    expected, curve, auc = archived(key, k, code, metrics, panel.budgets)
    native = int(key in d.CLIPPED)
    scores = []
    for clouds in panel.transform(y):
        scores.append([target.compare(np.maximum(x, 0) if native else x)[0]
                       for target, x in zip(panel.targets, clouds, strict=True)])
    match(scores, expected, "native per-query scores")
    results = dict(model=panel.evaluate(y), control=panel.evaluate(panel.control), affine=panel.evaluate(panel.affine))
    model = results["model"]
    replay = model["scores"][native][0]
    match(np.asarray(model["curves"])[:, native, 0], curve, "native budget curve")
    match(replay, auc, "archived fold AUC")
    match(replay, ref["original_model"], "paper fold AUC")
    match(results["affine"]["scores"][native][0], ref["added_score"], "paper affine AUC")
    audit = dict(**info, method=ref["model"], gpu=run["gpu"], pred_sha256=run["pred_sha256"],
                 original=auc, replay=replay, query_scores=expected.size, per_query_check="PASS",
                 max_query_difference=float(np.abs(scores-expected).max()), raw_negative_fraction=float((y < 0).mean()))
    rows = []
    for i, mode in enumerate(d.MODES):
        for j, metric in enumerate(d.METRICS):
            row = dict(key=key, task="E", source=key[2:], method=ref["model"], transform=mode, metric=metric,
                       native=int(native == i and j == 0), fold=k, replicate=1, seed=info["seed"],
                       n_queries=len(panel.targets), budgets=" ".join(map(str, panel.budgets)),
                       pred_sha256=run["pred_sha256"], id=fid, code=code)
            for name, result in results.items():
                row[name] = result["scores"][i][j]
                row[name+"_curve"] = json.dumps([node[i][j] for node in result["curves"]])
            rows.append(row)
    return rows, audit


def verify(dest):
    archive = d.pilot.REF/"paired_groups.csv"
    refs = {fid: {} for fid in JOBS}
    with archive.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["id"] in JOBS:
                folds, k = refs[row["id"]], int(row["group"])
                assert k not in folds
                folds[k] = row
    rows, audits, coverage, failures = [], [], [], []
    for fid, folds in refs.items():
        key, code, _ = JOBS[fid]
        assert set(folds) == set(d.EXPECTED[key])
        sample = next(iter(folds.values()))
        pending, errors = [], []
        for k, ref in sorted(folds.items()):
            try:
                block, audit = verify_one(dest, fid, k, ref)
                audits.append(audit)
                pending.extend(block)
                print("verified", fid, k, audit["replay"], flush=True)
            except Exception as exc:
                traceback.print_exc()
                errors.append(f"fold {k}: {type(exc).__name__} {str(exc)[:320]}")
        if errors:
            failures.append(fid)
        else:
            rows.extend(pending)
        coverage.append(dict(id=fid, task="E", source=sample["source"], method=sample["model"],
            setting=sample["setting"], n_folds=len(folds), verified_folds=len(folds)-len(errors),
            included=int(not errors), reason=" | ".join(errors) or "All query, budget and fold scores verified."))
    for name, items in (("folds", rows), ("checks", audits), ("coverage", coverage), ("summary", d.summarize(rows))):
        if items:
            d.write_table(dest/f"{name}.csv", items)
        else:
            (dest/f"{name}.csv").write_text("", encoding="utf-8")
    d.write_json(dest/"audit.json", dict(settings=len(refs), included=len(refs)-len(failures), failed=failures,
                 folds=sum(r["native"] for r in rows), archived_table_sha256=d.sha(archive), rtol=RTOL, atol=ATOL,
                 script_sha256=d.sha(Path(__file__)), diagnostics_sha256=d.sha(Path(d.__file__)),
                 projection_seed_base=d.RNG_SEED, directions=d.DIRECTIONS,
                 note="Native replay of one archived fit per fold. No fitting or new seed replicates. "
                      "Scores must agree at each query, budget, fold and paper entry before inclusion."))
    if failures:
        raise RuntimeError(f"Excluded {failures}. See coverage.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["B11", "B13", "verify"])
    parser.add_argument("--output", type=Path, default=d.P/"expanded"/"legacy_endpoint")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    args.output.mkdir(exist_ok=True, parents=True)
    if args.phase == "verify":
        verify(args.output)
    else:
        worker(args.phase, args.output, args.force)
