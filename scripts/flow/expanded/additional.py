"""Fixed Extra Trees and RBF kernel-ridge baselines on BioWM's archived B/E folds.

Run in the BioWM environment. No GPU libraries or test-driven model selection.
The original prediction loaders, sampling, score functions and baseline checks
remain in use. A small in-memory change routes runtime metadata to f.stats.
"""
import argparse
import ast
import csv
import gc
import importlib
import inspect
import json
import os
from pathlib import Path
from statistics import mean
import sys
import traceback
from types import ModuleType, SimpleNamespace

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
SRC = P/"src" if (P/"src"/"pilot.py").is_file() else P
sys.path.insert(0, str(SRC))
import pilot
from pilot import digest, save

ROOT = HERE/"additional"
METHODS = ("extratrees", "rbf_krr")
PANELS = {
    "B_M04": ("imaging", [1, 2]), "B_O01": ("pilot", [480, 600]),
    "B_O02": ("pilot", [60, 120]), "B_O03": ("guide", [1, 2]),
    "B_O04": ("pilot", [5760, 7200]), "B_O06": ("pilot", [360, 960]),
    "E_O04": ("pilot", [1, 2, 3, 4, 5]), "E_O08": ("combo", [1, 2, 3]),
    "E_O10": ("donors", [1, 2, 3]), "E_O03": ("pooled", list(range(1, 7))),
    "E_O07known": ("pooled", [1]), "E_O07novel": ("pooled", [1, 2, 3]),
    "E_O09known": ("plates", list(range(1, 15))), "E_O09all": ("plates", list(range(1, 15))),
}
pilot.DATA["B_O06"] = "O06/a2-endpoint-pool-v1"
CONFIG = dict(trees=128, max_features=0.75, max_leaf_nodes=192, alpha=0.1,
              pcs_per_block=8, block_weights=[1.0, .5, .5, 1.0, 1.5],
              kernel_scale="median nonzero squared distance, similarity 0.5",
              time_target="velocity weighted by squared interval",
              training_seed="first archived seed", selection="fixed, no tuning")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def features(x, cov, timed):
    # No target sample or target-derived feature is used here.
    x = np.asarray(x, dtype=float)
    cov = np.asarray(cov, dtype=float)
    require(x.ndim == 2 and len(x) and len(cov) >= 2, "Invalid source or covariates")
    dt = float(cov[1]-cov[0]) if timed else 1.
    require(dt > 0, "Nonpositive observed interval")
    clock = np.array([cov[0], cov[1], dt]) if timed else np.empty(0)
    return (x.mean(0), x.std(0), (x > 0).mean(0), clock, cov[2:]), dt


def encoder(train):
    # Each expression summary has its own training-only projection. Scale a
    # whole block at once so a rare one-hot ID cannot acquire a huge z score.
    transforms = []
    for i, (values, weight) in enumerate(zip(zip(*train), CONFIG["block_weights"], strict=True)):
        z = np.stack(values)
        if z.shape[1] == 0 or np.max(np.ptp(z, axis=0)) < 1e-10:
            continue
        center = z.mean(0)
        z = z - center
        axes = None
        if i < 3 and z.shape[1] > CONFIG["pcs_per_block"]:
            _, s, vt = np.linalg.svd(z, full_matrices=False)
            rank = min(CONFIG["pcs_per_block"], int((s > max(1e-10, s[0]*1e-9)).sum()))
            if rank == 0:
                continue
            axes = vt[:rank].T.copy()
            axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(rank)])
            z = z @ axes
        rms = np.sqrt(np.square(z).sum(1).mean())
        transforms.append((i, center, axes, weight/rms))

    def transform(groups):
        blocks = []
        for i, center, axes, scale in transforms:
            z = np.stack([row[i] for row in groups]) - center
            blocks.append((z if axes is None else z @ axes) * scale)
        return np.column_stack(blocks) if blocks else np.ones((len(groups), 1))
    return transform


def fit_model(method, key, pairs, seed, splits):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.kernel_ridge import KernelRidge
    from scipy.spatial.distance import pdist

    timed = key.startswith("B_") or key == "E_O04"
    records = [features(x, c, timed) for x, _, c in pairs]
    train, dt = zip(*records)
    dt = np.asarray(dt)
    transform = encoder(train)
    design = transform(train)
    shift = np.stack([np.mean(y, axis=0, dtype=float) - row[0]
                      for (_, y, _), row in zip(pairs, train, strict=True)])
    target = shift / dt[:, None]
    # Squared intervals give squared loss on shifts in the original coordinates.
    weights = dt**2 / np.mean(dt**2)
    intercept = np.average(target, axis=0, weights=weights)
    stats = dict(method=method, seed=int(seed), sklearn=sklearn.__version__, numpy=np.__version__,
                 train_groups=len(train), dimensions=design.shape[1], timed=timed,
                 train_intervals=[float(dt.min()), float(dt.max())], config=CONFIG,
                 predict_calls=0, prediction_groups=0, beyond_train_interval=0)
    if method == "extratrees":
        model = ExtraTreesRegressor(n_estimators=CONFIG["trees"], max_features=CONFIG["max_features"],
            max_leaf_nodes=CONFIG["max_leaf_nodes"], random_state=seed, n_jobs=1, bootstrap=False)
    elif method == "rbf_krr":
        dist = pdist(design, metric="sqeuclidean")
        nonzero = dist[dist > 1e-12]
        gamma = float(np.log(2) / np.median(nonzero)) if len(nonzero) else 1.
        stats["gamma"] = gamma
        model = KernelRidge(kernel="rbf", alpha=CONFIG["alpha"], gamma=gamma)
    else:
        raise KeyError(method)
    model.fit(design, target-intercept, sample_weight=weights)

    def predict(source, cov):
        source = np.asarray(source)
        parts = splits(source, cov)
        require(sum(parts) == len(source) and min(parts) > 0, f"Invalid source grouping for {key}")
        chunks = np.split(source, np.cumsum(parts)[:-1])
        rows, horizons = zip(*(features(x, cov, timed) for x in chunks))
        h = np.asarray(horizons)
        pred = np.asarray(model.predict(transform(rows))).reshape(len(rows), -1) + intercept
        result = source + np.repeat(pred*h[:, None], parts, axis=0)
        require(result.shape == source.shape and np.isfinite(result).all(), "Invalid prediction")
        stats["predict_calls"] += 1
        stats["prediction_groups"] += len(parts)
        stats["beyond_train_interval"] += int(((h < dt.min()-1e-7) | (h > dt.max()+1e-7)).sum())
        return result.astype(np.float32)
    predict.stats = stats
    return predict


def partitions(module, key, k):
    # Only inspect the same visible inputs as the corresponding prediction runner.
    # Support and query source populations are never pooled together.
    if key in ("B_O01", "B_O02", "B_O04", "B_O06"):
        return lambda x, c: [256]*32
    if key in ("E_O09known", "E_O09all", "E_O10"):
        return lambda x, c: [32]*(len(x)//32)
    if key == "E_O08":
        _, vocab, panels, _, _ = module.data(k)
        lookup = {}
        for label in sorted(set(panels[0]["conditions"])):
            code = tuple(module.encode([label], vocab)[0])
            lookup[code] = [int(np.sum(p["conditions"] == label)) for p in panels]
        return lambda x, c: lookup[tuple(c[2:])]
    if key.startswith("E_O07") or key == "E_O03":
        _, vocab, _, panels, _, _ = module.data(key, k)
        if key == "E_O07known":
            sizes = [[int(np.sum(p["targets"].astype(str) == label)) for p in panels]
                     for label in vocab]
            return lambda x, c: [n for n in sizes[int(np.argmax(c[2:]))] if n]
        # Unseen targets share an unknown vector. Only separate acquisition
        # roles, never use unseen target IDs to make a new feature.
        lengths = [len(p["controls"]) for p in panels]
        return lambda x, c: lengths
    return lambda x, c: [len(x)]


def prediction_runner(module):
    # The archived functions hard-code GPU-specific metadata for two methods.
    # Substitute only that final branch with the existing f.stats assignment.
    tree = ast.parse(inspect.getsource(module.predict))
    branches = [n for n in ast.walk(tree) if isinstance(n, ast.If)
                and ast.unparse(n.test) in ("a.method == 'devo'", "args.method == 'devo'")]
    require(len(branches) == 1 and len(branches[0].body) == 1
            and "f.stats" in ast.unparse(branches[0].body[0]), f"Unexpected runner {module.__name__}")
    branches[0].test = ast.Constant(value=True)
    ast.fix_missing_locations(tree)
    ns = vars(module).copy()
    exec(compile(tree, module.__file__, "exec"), ns)
    return ns["predict"]


def check_run(out, method, key, k, module):
    run = read(out/"run.json")
    require((run["method"], run["key"], run["fold"]) == (method, key, k), "Mismatched run")
    require(run["seed"] == run["backend"]["seed"] == (20261123 if key == "E_O10" else 20261122)+k,
            "Mismatched seed")
    require(run["runner_sha256"] == digest(Path(module.__file__))
            and run["adapter_sha256"] == digest(Path(__file__)), f"Code changed for {out}")
    require(run["pred_sha256"] == digest(out/"pred.npy"), f"Prediction hash mismatch for {out}")
    return run


def process(method, key, k, out):
    module = importlib.import_module(PANELS[key][0])
    args = SimpleNamespace(method=method, key=key, batch=None, steps=None, width=None)
    extra = (key,) if module is pilot else ()
    if not (out/"run.json").is_file():
        out.mkdir(exist_ok=True, parents=True)
        splits = partitions(module, key, k)
        alias = method + "_adapter"
        adapter = ModuleType(alias)
        adapter.__file__ = __file__
        adapter.fit = lambda pairs, steps, batch, seed, width, folder: fit_model(method, key, pairs, seed, splits)
        require(alias not in sys.modules, f"Adapter name collision {alias}")
        sys.modules[alias] = adapter
        try:
            prediction_runner(module)(args, *extra, k, out)
        finally:
            sys.modules.pop(alias, None)
    check_run(out, method, key, k, module)
    if not (out/"metrics.json").is_file():
        score = module.evaluate if module is pilot else module.score
        score(args, *extra, k, out)


def table(name, rows):
    if not rows:
        return
    path = ROOT/name
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def summarize():
    evidence, rows, summary = {}, [], []
    for key, (name, folds) in PANELS.items():
        module = importlib.import_module(name)
        for method in METHODS:
            panel = []
            for k in folds:
                out = ROOT/"runs"/method/key/str(k)
                if not (out/"metrics.json").is_file():
                    continue
                run = check_run(out, method, key, k, module)
                report = read(out/"metrics.json")
                require(report["archive_control_check"] == "PASS" and report["pred_sha256"] == run["pred_sha256"]
                        and (report["method"], report["key"], report["fold"]) == (method, key, k), str(out))
                vals = report["scores"]
                curve = ["", "", ""]
                if key.startswith("E_"):
                    curve = report["curves"]["model"]
                    require(len(curve) in (2, 3), str(out))
                    np.testing.assert_allclose((sum(curve)+sum(curve[1:-1]))/(2*(len(curve)-1)), vals["model"])
                    if len(curve) == 2:
                        curve = [curve[0], "", curve[1]]
                require(all(np.isfinite(x) for x in vals.values()), str(out))
                row = dict(task=key[0], source=key[2:], method=method, replicate=1, fold=k,
                           seed=run["seed"], steps="", metric=report["metric"], score=vals["model"],
                           persistence_or_control=vals["control" if key.startswith("E_") else "persistence"],
                           affine=vals["affine"], budget_zero=curve[0], budget_mid=curve[1], budget_max=curve[2],
                           seconds=run["wall_seconds"], negative_fraction_raw=run["negative_fraction"],
                           archive_controls="PASS", pred_sha256=run["pred_sha256"])
                rows.append(row)
                panel.append(row)
                evidence[f"run1/{method}/{key}/{k}"] = dict(run=run, metrics=report)
            if len(panel) == len(folds):
                vals = {field: mean(r[field] for r in panel) if panel[0][field] != "" else ""
                        for field in ("score", "persistence_or_control", "affine", "budget_zero",
                                      "budget_mid", "budget_max")}
                summary.append(dict(task=key[0], source=key[2:], method=method, folds=len(folds),
                                    training_seeds=1, metric=panel[0]["metric"], **vals, seed_sd="",
                                    seconds=sum(r["seconds"] for r in panel), first_seed=vals["score"],
                                    seed_2="", seed_3=""))
    table("folds.csv", rows)
    table("summary.csv", summary)
    save(ROOT/"evidence.json", evidence)
    save(ROOT/"status.json", dict(completed=len(rows), expected=122, complete_panels=len(summary),
                                  expected_panels=28, config=CONFIG))
    lines = ["# 两种额外的群体预测基线", "",
             f"已核对 {len(rows)}/122 次折级评分，表中仅列出已完成全部折的设置。"
             "B 为能量距离，E 为按预算归一化的误差曲线面积，均为折等权且越低越好。",
             "", "| 面板 | 模型 | 折数 | 模型误差 | 沿用群体 | 平移参照 |",
             "|---|---|---:|---:|---:|---:|"]
    for r in summary:
        label = "Extra Trees" if r["method"] == "extratrees" else "RBF 核岭回归"
        lines.append(f"| {r['task']}_{r['source']} | {label} | {r['folds']} | {r['score']:.5f} "
                     f"| {r['persistence_or_control']:.5f} | {r['affine']:.5f} |")
    lines += ["", "## 方法及边界", "",
        "两种模型均以训练群体对为样本，多输出回归预测群体均值的位移，向每个源细胞加上相同位移。"
        "这保留了群体内相对差异，无法生成新的异质性。源群体均值、标准差和正值比例三个特征块分别用训练数据"
        "做主成分投影，最多保留 8 个方向。另加入可见时间与已知条件。各块按训练组中心化和均方根缩放，"
        "权重依次为 1、0.5、0.5、1、1.5，恒定块舍去。未见靶点共用未知向量，按查询或支持批次分开汇总。", "",
        "B 及 E_O04 拟合单位时间位移，以时间间隔平方加权，预测时乘回请求的间隔。"
        "树模型在已见特征范围外沿用叶节点估计，核岭在远离训练数据时趋向加权平均速率。"
        "只有一个训练间隔时，延长时间依赖匀速假设。其余任务直接拟合均值差。", "",
        "Extra Trees 使用 128 棵树，每次分裂考虑 75% 的特征，每棵树最多 192 个叶节点。"
        "核岭回归的正则系数为 0.1，非零训练组平方距离的中位数对应核值 0.5。"
        "参数固定，未通过测试误差选择。两模型均使用原始第一轮种子和原始评分器。"
        "核岭回归在给定数据时是确定的。O09 的两种面板共用实验板。", "",
        "[折级分数](folds.csv) · [等权汇总](summary.csv) · [运行及评分记录](evidence.json)", ""]
    (ROOT/"README.md").write_text("\n".join(lines), encoding="utf-8")
    print("VERIFIED", len(rows), "fold runs,", len(summary), "complete panel-method settings", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", "--key", action="append", choices=PANELS)
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--summary-only", action="store_true")
    a = parser.parse_args()
    require(__debug__, "Archive integrity checks require Python without -O")
    if a.fold is not None and (not a.panel or len(a.panel) != 1 or a.fold not in PANELS[a.panel[0]][1]):
        parser.error("--fold requires one matching --panel")
    ROOT.mkdir(exist_ok=True, parents=True)
    failed = []
    if not a.summary_only:
        import sklearn
        print("sklearn", sklearn.__version__, "numpy", np.__version__, flush=True)
        for key in a.panel or PANELS:
            for k in [a.fold] if a.fold is not None else PANELS[key][1]:
                for method in a.method or METHODS:
                    try:
                        process(method, key, k, ROOT/"runs"/method/key/str(k))
                    except Exception:
                        traceback.print_exc()
                        failed.append((method, key, k))
                    gc.collect()
    summarize()
    if failed:
        raise RuntimeError(f"Failed folds {failed}")


if __name__ == "__main__":
    main()
