"""Replay O03/O07 transfer checkpoints. Run from the BioWM-Bench root.

python3 -B "$P/expanded/legacy_genetic.py"
Use --ids F212 F213 to retry selected settings, or --collect for tables only.
Initial launch requires only the stdlib. Workers use existing project runtimes.
No fitting, optimization, downloads or writing to archived run directories.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace


HERE = Path(__file__).resolve()
OUT = HERE.parent / "legacy_genetic"
SETTINGS = {
    "F212": ("E_O03", "B09", "B09-shared-flow-h100"),
    "F213": ("E_O03", "B10", "B10-shared-flow-h100"),
    "F214": ("E_O03", "B11", "B11-go-h100"),
    "F215": ("E_O03", "B12", "B12-h100"),
    "F216": ("E_O03", "B13", "B13-go-h100"),
    "F217": ("E_O03", "B14", "B14-h100"),
    "F218": ("E_O03", "B15", "B15-h100"),
    "F221": ("E_O07known", "B11", "B11-h100"),
    "F222": ("E_O07novel", "B12", "B12-h100"),
    "F223": ("E_O07novel", "B12", "B12-default-go-h100"),
    "F224": ("E_O07known", "B13", "B13-h100"),
    "F225": ("E_O07novel", "B14", "B14-public-go-h100"),
    "F226": ("E_O07novel", "B15", "B15-30epoch-h100-matched"),
}
ENV = dict(B09="base", B10="base", B11="cpa", B12="gears", B13="state", B14="txpert", B15="gears")
SRC = {
    "B09": "ba55e8ddecfb74874047517952ab799326b4126d",
    "B10": "4e79ada3ce96feeb3f51ba02c7d999e095eaf7e8",
    "B11": "fbd7c0250edc23eff003a10c99655579c53afd63",
    "B12": "f374e43e197b295016d80395d7a54ddb81cc6769",
    "B13": "9bbfe78a434a55205e4de834e1ea99f85f7a3add",
    "B14": "08d82eea86746b044cf7531f4ec8c5f60e1cb73f",
    "B15": "a5be849797eb26e098c7002b819a5261f51dbead",
}
STORE = Path.cwd() / "persistent/biowm-share"
ASSETS = STORE / "payload/models/pretrained"
DEVICE = "cuda"


def source(code):
    path = STORE / "runtime-source" / code / SRC[code]
    return path / "src" if code == "B13" else path


def restore(model, ckpt):
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(DEVICE).eval()


def flow(c):
    from biowm import m04_scnode, m04_mioflow
    if c.code == "B09":
        from optim.running import constructscNODEModel
        impl = m04_scnode
        model = constructscNODEModel(c.width, **impl.SCNODE_SETTINGS)
    else:
        from mioflow.gaga import Autoencoder
        from mioflow.core.models.ode_model import ODEFunc
        impl = m04_mioflow
        state = c.ckpt["state_dict"]
        gaga = Autoencoder(len(state["projection"]), impl.GAGA_SETTINGS["latent_dim"])
        gaga.input_scaler = SimpleNamespace(mean_=state["input_mean"].numpy(), scale_=state["input_scale"].numpy())
        pca = SimpleNamespace(components_=state["projection"].numpy(), mean_=state["feature_mean"].numpy())
        drift = ODEFunc(input_dim=gaga.latent_dim, hidden_dim=impl.MIOFLOW_MODEL["hidden_dim"])
        model = impl.FluorescenceFlow(gaga, pca, drift)
    model = restore(model, c.ckpt)
    # Same draw order as o03_b_flows.score, including its explicit reseed.
    torch.manual_seed(c.seed)
    result = [np.empty_like(p["controls"], dtype=float) for p in c.panels]
    for name in c.part["heldout_targets"]:
        for p, out in zip(c.panels, result, strict=True):
            rows = p["targets"] == name
            out[rows] = impl.predict(model, p["controls"][rows], 1.0, DEVICE).double().cpu().numpy()
    return result


@lru_cache(None)
def prior(targets):
    from biowm.o03_b_state import read_graph
    return read_graph(ASSETS / "B14/author_prior/data/graphs/go/go_top_50.csv", set(targets))


def condition_codes(c):
    from biowm.o03_b_state import unseen_codes
    from biowm.o07_benchmark import CONTROL
    graph = prior(tuple(sorted({*c.spec["targets"], CONTROL})))
    codes, usage = unseen_codes(graph, c.part["training_targets"], c.part["heldout_targets"])
    if "query_code_basis" in c.metrics:
        assert c.metrics["query_code_basis"] == usage
    return codes


def state(c):
    from biowm.o03_b_state import estimate
    from biowm.o10_benchmark import make_state_model
    from biowm.population_state import CELL_SET
    if c.key == "E_O03":
        assert c.ckpt["vocabulary"] == c.part["training_targets"]
        codes = condition_codes(c)
    else:
        indices = c.ckpt["target_codes"]
        assert indices == {name: i for i, name in enumerate(sorted(set(c.train["targets"])))}
        eye = np.eye(len(indices), dtype="f")
        codes = {name: eye[i] for name, i in indices.items()}
    model = restore(make_state_model(c.width, CELL_SET, len(c.part["training_targets"]), DEVICE), c.ckpt)
    result = []
    for p in c.panels:
        out = np.empty_like(p["controls"], dtype=float if c.key == "E_O03" else p["controls"].dtype)
        for name in sorted(set(p["targets"])):
            mask = p["targets"] == name
            x = torch.as_tensor(p["controls"][mask], device=DEVICE)
            out[mask] = estimate(model, x, codes[name]).cpu().numpy()
        result.append(out)
    return result


def graph_model(c):
    from biowm.o07_benchmark import CONTROL
    genes = c.ckpt["perturbation_gene_order"]
    assert genes == sorted((set(c.part["training_targets"]) | set(c.part["heldout_targets"])) - {CONTROL})
    mapping = {name: i for i, name in enumerate(genes)}
    mapping[CONTROL] = -1
    if c.code == "B12":
        from biowm.o07_gears import MODEL, BATCH_SIZE, batch
        from gears.model import GEARS_Model
        model = restore(GEARS_Model({**MODEL, **c.ckpt["graphs"], "device": DEVICE,
                                     "num_genes": c.width, "num_perts": len(genes)}), c.ckpt)
        size = BATCH_SIZE

        def predict(x, labels):
            return model(batch(x, labels, mapping))
    else:
        from gspp.models.txpert import TxPert
        from biowm.o07_txpert import ARCHITECTURE, BATCH, CONTROL_MODEL, PERT_MODEL
        graph = SimpleNamespace(graph_dict={"go": (c.ckpt["edge_index"], c.ckpt["edge_weight"], len(genes))})
        model = restore(TxPert(input_dim=c.width, output_dim=c.width, adata_output_dim=c.width,
                              graph=graph, device=DEVICE, cntr_model_args=dict(CONTROL_MODEL),
                              pert_model_args=dict(PERT_MODEL), **ARCHITECTURE), c.ckpt)
        size = BATCH

        def predict(x, labels):
            return model(x, [[mapping[name]] for name in labels], None)[0]
    assert size == c.config["batch_size"]
    result = []
    for p in c.panels:
        x = torch.from_numpy(p["controls"]).to(DEVICE)
        result.append(np.concatenate([predict(x[j:j+size], p["targets"][j:j+size]).cpu().numpy()
                                      for j in range(0, len(x), size)]))
    return result


@lru_cache(None)
def embeddings(genes):
    # The project's reader verifies this pinned file digest before allowing
    # only its explicitly whitelisted NumPy array types.
    from biowm.o07_sclambda import read_embeddings
    return read_embeddings(ASSETS / "B15/GPT_3_5_gene_embeddings_3-large.pickle",
                           "f6678397972a4635e98fb475c0f7dc28012bb20d9ed76b5feb9be74e0d04d8bf", set(genes))


def sclambda(c):
    from biowm.o07_sclambda import SETTINGS
    from sclambda.model import Net
    assert c.config["settings"] == SETTINGS and not c.config["query_targets_without_embedding"]
    assert c.config["embedding_sha256"] == c.ckpt["embedding_sha256"] == (
        "f6678397972a4635e98fb475c0f7dc28012bb20d9ed76b5feb9be74e0d04d8bf")
    genes = tuple(sorted({name for part in c.spec["folds"].values() for name in part["heldout_targets"]}))
    vectors, count = embeddings(genes)
    assert count == c.config["embedding_genes_published"] and set(genes) <= vectors.keys()
    model = restore(Net(x_dim=c.width, p_dim=3072, latent_dim=SETTINGS["latent_dim"],
                        hidden_dim=SETTINGS["hidden_dim"], use_tg_coord=False), c.ckpt)
    center = c.ckpt["training_control_center"].numpy()[None, :]
    result = []
    for p in c.panels:
        out = np.empty_like(p["controls"])
        torch.manual_seed(c.seed + 1)
        for name in sorted(set(p["targets"])):
            rows = p["targets"] == name
            x = torch.from_numpy(p["controls"][rows] - center).float().to(DEVICE)
            z = torch.from_numpy(np.tile(vectors[name], (len(x), 1))).float().to(DEVICE)
            out[rows] = model(x, z)[0].cpu().numpy() + center
        result.append(out)
    return result


def cpa(c):
    import pandas as pd
    from anndata import AnnData
    from biowm.o03_b_cpa import partitions, transfer
    from biowm.o07_benchmark import CONTROL
    from biowm.o08_cpa import upstream, FIT
    cls, keys = upstream(source(c.code))
    if c.key == "E_O03":
        expr, labels = c.train["expression"], c.train["targets"]
        split = partitions(labels, c.part["training_targets"], c.seed)
    else:
        # Match the original CPA registration, including unique control IDs.
        expr, labels, split = [], [], []
        for name, rows, ids in (
                ("train", c.train, c.part["training_matched_control_ids"]),
                ("validation", c.validation, c.part["validation"]["matched_control_cell_ids"])):
            _, indices = np.unique(ids, return_index=True)
            ctrl = rows["controls"][np.sort(indices)]
            expr.extend([rows["expression"], ctrl])
            labels.extend(rows["targets"].tolist() + [CONTROL]*len(ctrl))
            split.extend([name]*(len(rows["targets"]) + len(ctrl)))
        expr = np.concatenate(expr)
    obs = pd.DataFrame(dict(condition=labels, dose=np.where(np.asarray(labels)==CONTROL, "0.0", "1.0"), split=split),
                       index=[f"cell-{i}" for i in range(len(labels))])
    adata = AnnData(X=expr.astype("f", copy=False), obs=obs, var=pd.DataFrame(index=c.part["features"]))
    cls.pert_encoder = cls.covars_encoder = cls.pert_smiles_map = None
    cls.setup_anndata(adata, perturbation_key="condition", control_group=CONTROL, dosage_key="dose",
                      is_count_data=False, categorical_covariate_keys=[], max_comb_len=1)
    arch = {k: v for k, v in FIT.items() if k not in (
        "epochs", "batch_size", "n_epochs_pretrain_ae", "n_epochs_adv_warmup")}
    wrapper = cls(adata, split_key="split", valid_split="validation", use_rdkit_embeddings=False,
                  seed=c.seed, **arch)
    assert wrapper.pert_encoder == c.ckpt["perturbation_order"]
    module = restore(wrapper.module, c.ckpt)

    def predict(inputs):
        labels = inputs["conditions"]
        x = torch.from_numpy(inputs["controls"].astype("f", copy=False)).to(DEVICE)
        ids = torch.tensor([[wrapper.pert_encoder[g]] for g in labels], device=DEVICE, dtype=torch.long)
        _, inverse = np.unique(labels, return_inverse=True)
        indices = torch.from_numpy(inverse).unsqueeze(1).to(DEVICE)
        result = []
        for row in torch.arange(len(x), device=DEVICE).split(FIT["batch_size"]):
            t = {keys.X_KEY:x[row], keys.PERTURBATION_KEY:indices[row], keys.PERTURBATIONS:ids[row],
                 keys.PERTURBATIONS_DOSAGES:torch.ones_like(ids[row], dtype=torch.float32)}
            result.append(module.get_expression(t, n_samples=1)["px"].cpu().numpy())
        return np.concatenate(result)

    if c.key == "E_O03":
        result = [np.empty_like(p["controls"], dtype=float) for p in c.panels]
        for name, code in condition_codes(c).items():
            for i in (1, 0):
                p = c.panels[i]
                rows = p["targets"] == name
                result[i][rows] = transfer(predict, p["controls"][rows],
                                            c.part["training_targets"], code, DEVICE).cpu().numpy()
        return result
    return [predict(dict(controls=p["controls"], conditions=p["targets"])) for p in c.panels]


def score(c, panel, values):
    # The historical NumPy scorers operate on the actual array dtype (usually
    # float32), while O03 flows/CPA/State promoted to double before correction.
    # Always clip only AFTER the support update and convert to double for metrics.
    for p, value in zip(c.panels, values, strict=True):
        assert value.shape == p["controls"].shape and np.isfinite(value).all()
    doc = c.metrics["scores"][c.code] if "scores" in c.metrics else c.metrics
    nodes = doc["points"] if "points" in doc else doc["budgets"]
    assert [node["budget"] for node in nodes] == panel.budgets
    names = sorted(set(c.panels[0]["targets"]))
    masks = [{name: p["targets"] == name for name in names} for p in c.panels]
    curves, errors, neg = [], [], []
    residuals = {name: [] for name in names}
    for i, node in enumerate(nodes):
        if i:
            support = c.load(c.roles[i]+"-truth")["expression"]
            diff = support - values[i]
            for name in names:
                residuals[name].append(diff[masks[i][name]].mean(axis=0))
        original = node["by_target"] if "by_target" in node else node["energy_distance_by_arm"]
        assert set(original) == set(names)
        groups, negatives, entries = [], 0, 0
        for name, target in zip(names, panel.targets, strict=True):
            y = values[0][masks[0][name]]
            if i:
                y = y + np.mean(residuals[name], axis=0)
            groups.append(target.both(y))
            negatives += int((y < 0).sum())
            entries += y.size
        neg.append(negatives/entries)
        observed = np.asarray(groups)[:, 0, 0]
        expected = np.asarray([original[name] for name in names])
        match(observed, expected, f"{c.fid}/{c.k}/arm/budget-{i}")
        errors.append(float(np.max(np.abs(observed-expected))))
        curves.append(np.mean(groups, axis=0))
        match(curves[-1][0, 0], node.get("query_macro_energy", node.get("energy_distance")),
              f"{c.fid}/{c.k}/budget-{i}")
    arr = np.asarray(curves)
    auc = np.average((arr[:-1]+arr[1:])/2, axis=0, weights=np.diff(panel.budgets))
    assert np.isfinite(auc).all()
    match(auc[0, 0], doc["budget_auc"], c.fid+" original AUC")
    match(auc[0, 0], c.ref["original_model"], c.fid+" paper fold")
    return dict(scores=auc.tolist(), curves=arr.tolist()), max(errors), neg


def references(c, panel):
    rows = table(d.pilot.REF/f"transfer_{c.key[2:]}.csv")
    values = dict(control=panel.evaluate(panel.control), affine=panel.evaluate(panel.affine))
    for name, result in values.items():
        ref, = [r for r in rows if int(r["fold"]) == c.k and r["control"] == name]
        assert c.fid in ref["ids"].split() and list(map(int, ref["budgets"].split())) == panel.budgets
        match(result["scores"][0][0], ref["auc"], name)
        match(np.asarray(result["curves"])[:, 0, 0], np.fromstring(ref["energies"], sep=" "), name)
    match(values["affine"]["scores"][0][0], c.ref["added_score"], "affine_control")
    return values


def replay(fid, k, ref):
    key, code, folder = SETTINGS[fid]
    assert ref["source"] == key[2:5] and ref["code"] == code and key not in d.CLIPPED
    root = d.pilot.RUN/d.pooled.DATA[key][0]
    path = root/folder/f"{code}.fold-{k}.pt"
    spec = d.read(root/"run-spec.json")
    info = spec["folds"][str(k)]
    config = d.read(path.parent/"fit-spec.json")
    lock = d.read(path.parent/"runtime-lock.json")
    metrics = d.read(path.with_suffix(".metrics.json"))
    assert config.get("method", code) == code
    assert config.get("upstream_revision", config.get("model", {}).get("revision")) == SRC[code]
    for field in ("benchmark_spec_sha256", "source_freeze_sha256"):
        if field in config:
            assert config[field] == d.sha(root/"run-spec.json")
    assert lock["packages"]["torch"] == torch.__version__, (lock["packages"]["torch"], torch.__version__)
    torch.set_num_threads(lock.get("threads", 1))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    train, _, roles, panels, load, manifest = d.pooled.data(key, k)
    assert config.get("input_pointer_sha256", manifest) == manifest
    seed = d.pilot.SEED+k
    torch.manual_seed(seed)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt["fold"] == metrics["fold"] == k
    assert ckpt.get("method", code) == code and ckpt.get("seed", seed) == seed
    for field in ("features", "feature_ids"):
        if field in ckpt:
            assert list(ckpt[field]) == list(info["features"])
    c = SimpleNamespace(fid=fid, key=key, code=code, k=k, seed=seed, part=info, spec=spec, config=config,
                        metrics=metrics, train=train, ckpt=ckpt, width=train["controls"].shape[1], panels=panels,
                        validation=load("validation") if key == d.pooled.KNOWN and code == "B11" else None)
    with torch.no_grad():
        fn = dict(B09=flow, B10=flow, B11=cpa, B12=graph_model, B13=state, B14=graph_model, B15=sclambda)[code]
        values = fn(c)
    # Query and support outcomes, fold scores and control scores are used only from here on.
    c.ref, c.load, c.roles = ref, load, roles
    panel = d.make_fold(key, k)
    assert panel.manifest == manifest
    result, err, neg = score(c, panel, values)
    baseline = references(c, panel)
    raw = np.concatenate(values)
    digest = hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
    audit = dict(id=fid, key=key, fold=k, method=ref["model"], code=code, checkpoint=str(path.relative_to(d.pilot.RUN)),
                 checkpoint_sha256=d.sha(path), metrics_sha256=d.sha(path.with_suffix(".metrics.json")),
                 manifest_sha256=manifest, original=float(ref["original_model"]), replay=result["scores"][0][0],
                 pred_sha256=digest, raw_negative_fraction=float((raw < 0).mean()), dtype=str(raw.dtype),
                 negative_fraction_by_budget=json.dumps(neg), per_query_check="PASS", max_abs_arm_error=err,
                 torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(), python=sys.version.split()[0],
                 numpy=np.__version__, scipy=d.scipy.__version__)
    rows = []
    for i, mode in enumerate(d.MODES):
        for j, metric in enumerate(d.METRICS):
            row = dict(key=key, task="E", source=key[2:], method=ref["model"], transform=mode, metric=metric,
                       native=int(i == j == 0), fold=k, replicate=1, seed=seed, n_queries=len(panel.targets),
                       budgets=" ".join(map(str, panel.budgets)), pred_sha256=digest, id=fid, code=code)
            for name, scores in dict(model=result, **baseline).items():
                row[name] = scores["scores"][i][j]
                row[name+"_curve"] = json.dumps([node[i][j] for node in scores["curves"]])
            rows.append(row)
    return rows, audit


def refs(fid):
    rows = [r for r in table(d.pilot.REF/"paired_groups.csv") if r["id"] == fid and r["task"] == "B"]
    lookup = {int(r["group"]): r for r in rows}
    assert len(rows) == len(lookup) and set(lookup) == set(d.EXPECTED[SETTINGS[fid][0]])
    return lookup


def worker(code, ids):
    if not torch.cuda.is_available():
        raise RuntimeError(f"GPU not available for {code} in the archived {ENV[code]} environment")
    torch.cuda.set_device(next((i for i in range(torch.cuda.device_count())
                                if "H100" in torch.cuda.get_device_name(i)), 0))
    print("Replay", code, torch.__version__, torch.cuda.get_device_name(), ids, flush=True)
    for fid in ids:
        assert SETTINGS[fid][1] == code
        rows, checks, errors = [], [], []
        for k, ref in sorted(refs(fid).items()):
            try:
                batch, check = replay(fid, k, ref)
                rows.extend(batch)
                checks.append(check)
                print("PASS", fid, k, check["replay"], "arm error", check["max_abs_arm_error"], flush=True)
            except Exception as exc:
                if not errors:
                    traceback.print_exc()
                errors.append(f"fold {k}: {type(exc).__name__} {str(exc)[:450]}")
                print("Excluded", fid, errors[-1], flush=True)
        d.write_json(OUT/"cache"/f"{fid}.json", dict(version=version(), checks=checks, errors=errors,
                                                   rows=[] if errors else rows))


def version():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
        HERE, HERE.with_name("diagnostics.py"), HERE.with_name("legacy_diag.py"),
        Path("reports/reconstruction/paired_groups.csv"))}


def collect():
    folds, summary, checks, coverage = [], [], [], []
    for fid, (key, code, folder) in SETTINGS.items():
        frozen = refs(fid)
        ref = next(iter(frozen.values()))
        path = OUT/"cache"/f"{fid}.json"
        data = d.read(path) if path.exists() else {}
        if data.get("version") != version():
            data = dict(errors=["No current replay for this setting."], checks=[], rows=[])
        check, errors = data["checks"], data["errors"]
        checks.extend(check)
        if not errors:
            assert {r["fold"] for r in check} == set(frozen) and len(check) == len(frozen)
            assert len(data["rows"]) == 6*len(check)
            for item in check:
                assert item["id"] == fid and item["per_query_check"] == "PASS"
                match(item["replay"], frozen[item["fold"]]["original_model"], fid)
            # Summarize one ID at a time to preserve both GEARS graph variants.
            items = d.summarize(data["rows"])
            assert len(items) == 6
            summary.extend(dict(**r, id=fid, code=code, setting=ref["setting"]) for r in items)
            folds.extend(data["rows"])
        coverage.append(dict(id=fid, key=key, task="E", source=ref["source"], code=code, method=ref["model"],
                             setting=ref["setting"], n_folds=len(frozen), verified_folds=len(check),
                             included=int(not errors), reason=" | ".join(errors) or "All arms, budgets and folds verified."))
    for name, values in (("folds", folds), ("summary", summary), ("checks", checks), ("coverage", coverage)):
        if values:
            d.write_table(OUT/f"{name}.csv", values)
        else:
            (OUT/f"{name}.csv").write_text("", encoding="utf-8")
    failed = [r["id"] for r in coverage if not r["included"]]
    d.write_json(OUT/"audit.json", dict(settings=len(coverage), included=len(coverage)-len(failed), failed=failed,
                 folds=sum(r["native"] for r in folds), signature=version(), projection_seed_base=d.RNG_SEED,
                 directions=d.DIRECTIONS, rtol=1e-8, atol=1e-10, note="One previous fit per fold. "
                 "Raw and nonnegative outputs after the original support correction. "
                 "Native per-arm energy, every budget and every fold must match the archived score. "
                 "This verifies scores, not bitwise identity of unavailable historical predictions."))
    print("Included", len(coverage)-len(failed), "of", len(coverage), "settings.", OUT, flush=True)
    if failed:
        print("Excluded", failed, "see coverage.csv", flush=True)


def launch(args):
    if not Path("RUN_BIOWM.sh").is_file() or not STORE.is_dir():
        raise RuntimeError("Please run from the BioWM-Bench project root")
    (OUT/"cache").mkdir(parents=True, exist_ok=True)
    base = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONDONTWRITEBYTECODE="1",
                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1",
                NUMBA_CACHE_DIR=str(OUT/"cache"/"numba"))
    if not args.collect:
        for code, env in ENV.items():
            ids = [fid for fid in args.ids if SETTINGS[fid][1] == code]
            if not ids:
                continue
            paths = [source(code)]
            if env in ("state", "cpa", "txpert"):
                paths.insert(0, STORE/"runtime-cache"/(env+"-h100")/"cuda-site")
            if code == "B10":
                paths.append(STORE/"runtime-overlays/mioflow")
            if code == "B11":
                receipt = STORE/"runtime-cache/cpa-h100/o10-recovery-site.tar.gz.sha256"
                if receipt.is_file():
                    digest = receipt.read_text().split()[0]
                    site = Path("/tmp/biowm-share/runtime")/("cpa-h100-recovery-"+digest)/"site"
                    if site.is_dir():
                        paths.insert(1, site)
            if code == "B14":
                paths.append(STORE/"runtime-overlays/txpert-h5py")
            if base.get("PYTHONPATH"):
                paths.append(base["PYTHONPATH"])
            run_env = dict(base, PYTHONPATH=os.pathsep.join(map(str, paths)))
            command = ["bash", "RUN_BIOWM.sh", "--python", env, "--", "-u", str(HERE),
                       "--worker", code, "--ids", *ids]
            for fid in ids:
                pending = dict(version=version(), errors=[f"{code} worker did not finish; see launcher output."],
                               rows=[], checks=[])
                (OUT/"cache"/f"{fid}.json").write_text(json.dumps(pending), encoding="utf-8")
            status = subprocess.run(command, env=run_env)
            if status.returncode:
                print("Worker failed", code, status.returncode, flush=True)
    subprocess.run(["bash", "RUN_BIOWM.sh", "--", "-u", str(HERE), "--worker", "collect"],
                   env=base, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", choices=list(SETTINGS), nargs="+", default=list(SETTINGS))
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--worker", choices=[*ENV, "collect"], help=argparse.SUPPRESS)
    options = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if options.worker:
        import diagnostics as d
        import numpy as np
        import torch
        from legacy_diag import match, table
        if options.worker == "collect":
            collect()
        else:
            worker(options.worker, options.ids)
    else:
        launch(options)
