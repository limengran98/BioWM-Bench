"""Paired, fold-weighted analysis of archived E_O08 scores. Requires NumPy only."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "results_full"
OUT = HERE / "o08"
MODELS = ("devo", "cellflow", "affine", "control")
LABELS = ("Devo", "CellFlow", "加性基线", "原始对照")
METRICS = ("auc", "budget_0", "budget_1", "budget_2")
POINTS = ("AUC", "预算 0", "预算 1", "预算 2")
PAIRS = ((0, 2), (1, 2), (0, 1), (0, 3), (1, 3))
REPS = (1, 2, 3)
FOLDS = (1, 2, 3)
BOOT = 50000
SEED = 20261227
TOL = 1e-12


def require(test, message):
    if not test:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=TOL, atol=TOL)


def average(x, folds):
    """Equal-weighted mean of fold means, including after an exclusion."""
    return np.stack([x[folds == f].mean(0) for f in np.unique(folds)]).mean(0)


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read():
    path = SRC / "evidence.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    keys = {f"run{r}/{m}/E_O08/{f}" for r in REPS for m in MODELS[:2] for f in FOLDS}
    require({k for k in raw if "/E_O08/" in k} == keys, "Expected 18 verified runs")
    names, folds, parts, seeds = [], [], [], []
    for f in FOLDS:
        anchor = raw[f"run1/devo/E_O08/{f}"]
        arms = sorted(anchor["metrics"]["queries"]["control"][0])
        require(len(arms) == (6 if f == 1 else 7), "Unexpected panel size")
        # axes are arm, method, training replicate, then AUC and three budgets.
        part = np.empty((len(arms), 4, 3, 4))
        for r in REPS:
            for j, m in enumerate(MODELS[:2]):
                key = f"run{r}/{m}/E_O08/{f}"
                run, met = raw[key]["run"], raw[key]["metrics"]
                for doc in (run, met):
                    require((doc["key"], doc["fold"], doc["method"]) == ("E_O08", f, m), key)
                require(run["seed"] == 20261122 + f + (r-1)*100000, key)
                require(run["manifest_sha256"] == anchor["run"]["manifest_sha256"], key)
                require(run["pred_sha256"] == met["pred_sha256"], key)
                require(met["archive_control_check"] == "PASS" and met["metric"] == "budget_auc", key)
                for dest, role in ((j, "model"), (2, "affine"), (3, "control")):
                    q = met["queries"][role]
                    require(len(q) == 3 and all(sorted(col) == arms for col in q), key)
                    b = np.array([[col[arm] for col in q] for arm in arms], dtype=float)
                    require(np.isfinite(b).all() and (b >= 0).all(), key)
                    vals = np.column_stack((b @ np.array([.25, .5, .25]), b))
                    close(vals.mean(0), [met["scores"][role], *met["curves"][role]])
                    if dest >= 2 and (r, j) != (1, 0):
                        close(vals, part[:, dest, 0])
                    part[:, dest, r-1] = vals
                for i, arm in enumerate(arms):
                    seeds.append(dict(fold=f, combination=arm, method=m, replicate=r,
                                      seed=run["seed"], **dict(zip(METRICS, part[i, j, r-1]))))
        names += arms
        folds += [f] * len(arms)
        parts.append(part)
    require(len(set(names)) == len(names) == 20, "Duplicated or missing combination")
    ff, cube = np.array(folds), np.concatenate(parts)
    close(cube[:, 2, :, 2:], cube[:, 3, :, 2:])
    base = average(cube, ff)
    with (SRC / "summary.csv").open(encoding="utf-8-sig", newline="") as fp:
        ref = {r["method"]: r for r in csv.DictReader(fp) if (r["task"], r["source"]) == ("E", "O08")}
    for j, m in enumerate(MODELS[:2]):
        row = ref[m]
        close(base[j].mean(0), [float(row[k]) for k in ("score", "budget_zero", "budget_mid", "budget_max")])
        close(base[j, :, 0], [float(row[k]) for k in ("first_seed", "seed_2", "seed_3")])
        close(base[j, :, 0].std(ddof=1), float(row["seed_sd"]))
        close(base[2:, 0, 0], [float(row["affine"]), float(row["persistence_or_control"])])
    return names, ff, cube, seeds


def exact_sign(x):
    x = x[np.abs(x) > TOL]
    n, wins = len(x), int((x > 0).sum())
    count = sum(math.comb(n, i) for i in range(min(wins, n-wins) + 1))
    return min(1., 2*count / (2**n))


def exact_flip(terms):
    """Two-sided exact random-sign test of a weighted paired contrast."""
    observed = abs(terms.sum())
    sums = np.zeros(1)
    for t in terms:
        sums = np.concatenate((sums + t, sums - t))
    return float((np.abs(sums) >= observed - TOL).mean())


def stats(x, folds):
    # The same sampled combinations are used for every paired method and endpoint.
    rng = np.random.default_rng(SEED)
    weights = np.empty(len(folds))
    boot = np.zeros((BOOT, *x.shape[1:]))
    for f in FOLDS:
        idx = np.flatnonzero(folds == f)
        n = len(idx)
        weights[idx] = 1 / (len(FOLDS) * n)
        counts = rng.multinomial(n, np.full(n, 1/n), size=BOOT)
        boot += (counts @ x[idx].reshape(n, -1)).reshape(boot.shape) / (n * len(FOLDS))
    avg = average(x, folds)
    result = {}
    for j, ref in PAIRS:
        for k, measure in enumerate(METRICS):
            d = x[:, ref, k] - x[:, j, k]
            by_fold = np.array([d[folds == f].mean() for f in FOLDS])
            delta = float(by_fold.mean())
            close(delta, avg[ref, k] - avg[j, k])
            lo, hi = np.quantile(boot[:, ref, k] - boot[:, j, k], [.025, .975])
            result[j, ref, k] = dict(
                method=MODELS[j], reference=MODELS[ref], metric=measure,
                model_score=avg[j, k], reference_score=avg[ref, k], improvement=delta,
                pct_reduction=100 * delta / avg[ref, k], bootstrap_lo=lo, bootstrap_hi=hi,
                combo_wins=int((d > TOL).sum()), combo_losses=int((d < -TOL).sum()),
                combo_ties=int((np.abs(d) <= TOL).sum()), combo_mean_improvement=d.mean(),
                combo_median_improvement=np.median(d), sign_p=exact_sign(d),
                paired_flip_p=exact_flip(weights*d), fold_flip_p=exact_flip(by_fold/3),
            )
    return result


def columns(x):
    vals = {f"{m}_{measure}": x[j, k] for j, m in enumerate(MODELS) for k, measure in enumerate(METRICS)}
    for j, ref in PAIRS:
        for k, measure in enumerate(METRICS):
            vals[f"{MODELS[ref]}_minus_{MODELS[j]}_{measure}"] = x[ref, k] - x[j, k]
    return vals


def make_tables(names, folds, cube):
    x = cube.mean(2)
    components = [name.split("+") for name in names]
    require(all(len(set(parts)) == len(parts) == 2 for parts in components), "Expected pairs")
    counts = Counter(v for parts in components for v in parts)
    combos = []
    for i, name in enumerate(names):
        row = dict(fold=folds[i], combination=name, component_1=components[i][0],
                   component_2=components[i][1], **columns(x[i]))
        for j, m in enumerate(MODELS[:2]):
            row[f"{m}_auc_sd"] = cube[i, j, :, 0].std(ddof=1)
            row[f"{m}_wins_affine_seeds"] = int((cube[i, j, :, 0] < x[i, 2, 0] - TOL).sum())
        combos.append(row)
    write("combinations.csv", combos)
    subset = []
    for f in FOLDS:
        subset.append(("fold", str(f), folds == f))
        subset.append(("omit_fold", str(f), folds != f))
    for drug in sorted(counts):
        subset.append(("omit_component", drug, np.array([drug not in parts for parts in components])))
    sensitivity = []
    for mode, label, mask in subset:
        n = [int(np.sum(mask & (folds == f))) for f in FOLDS]
        if mode == "omit_component":
            require(min(n) > 0, "An exclusion emptied a fold")
        sensitivity.append(dict(mode=mode, label=label, n_kept=sum(n),
                                fold_1=n[0], fold_2=n[1], fold_3=n[2],
                                **columns(average(x[mask], folds[mask]))))
    write("sensitivity.csv", sensitivity)
    return counts, combos, sensitivity


def report(names, ff, cube, tests, counts, combos, sensitivity):
    x = cube.mean(2)
    avg = average(x, ff)
    by_rep = average(cube, ff)
    main = tests[0, 2, 0]
    cf = tests[1, 2, 0]
    byfold = [row for row in sensitivity if row["mode"] == "fold"]
    omit = [row for row in sensitivity if row["mode"] == "omit_fold"]
    comp = [row for row in sensitivity if row["mode"] == "omit_component"]
    delta = "affine_minus_devo_auc"
    cf_delta = "affine_minus_cellflow_auc"
    direct = "cellflow_minus_devo_auc"
    mincomp = min(comp, key=lambda c: c[delta])
    maxcomp = max(comp, key=lambda c: c[delta])
    extremes = sorted(combos, key=lambda row: row[delta])
    first, second = counts.most_common(2)
    all3 = sum(row["devo_wins_affine_seeds"] == 3 for row in combos)
    wins = sum(row[delta] > 0 for row in combos)
    p = [
        "# O08 · 已知成分的新组合",
        "",
        f"Devo 的折等权平均误差为 **{avg[0,0]:.4f}**，比加性基线 {avg[2,0]:.4f} 低 "
        f"**{main['pct_reduction']:.1f}%**。20 个组合中有 **{wins} 个**的三次训练平均误差更低，"
        f"其中 {all3} 个在三次训练中都更低。CellFlow 的平均误差为 {avg[1,0]:.4f}，"
        f"在 {cf['combo_wins']} 个组合上胜过加性基线，但折等权均值高出 {-cf['improvement']:.4f}。",
        "",
        f"第 1 折对模型间排序影响最大。去掉这折，Devo 相对加性基线仍改善 {omit[0][delta]:.4f}，"
        f"但 CellFlow 会比 Devo 低 {-omit[0][direct]:.4f}。据此可以说 Devo 在这组留出组合上优于加性基线，"
        "两种模型的相对排名则受测试组合影响。",
        "",
        "## 按预算拆分误差",
        "",
        "每个预算下的误差为能量距离，越低越好。预算表示每种组合可用于校正的额外实测孔数。"
        "AUC 为归一化梯形面积，三个预算的权重依次为 ¼、½、¼。先按组合平均三次训练的分数，"
        "再在每折内对组合等权平均，最后对三个折等权平均。表中 Δ 为参照减去模型，正数表示模型误差更小。",
        "",
        "| 方法 | AUC | 预算 0 | 预算 1 | 预算 2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for j, name in enumerate(LABELS):
        p.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in avg[j]) + " |")
    components = (avg[2, 1:] - avg[0, 1:]) * [.25, .5, .25]
    p += [
        "",
        f"预算 0、1、2 分别为 Devo 的 AUC 改善贡献 {components[0]:.4f}、{components[1]:.4f}、"
        f"{components[2]:.4f}。加入第一个支持孔后，Devo 的误差较零预算略增 "
        f"{avg[0,2]-avg[0,1]:.4f}，第二个支持孔加入后才下降。",
        "",
        "加性基线用训练数据拟合成分的加性偏移，再平移匹配的对照细胞。评分时为每个组合加上支持孔的"
        "平均残差。对固定偏移而言，这个操作会把偏移恰好抵消。预算 1 和 2 下两种基线的逐组合误差"
        "在浮点精度内相同，因此两项比较共享同一份证据。",
        "",
        "## 和加性基线逐项配对",
        "",
        "| 模型 | 指标 | 折等权 Δ | 折内分层重抽样 95% 区间 | 胜出组合 | 组合 Δ 中位数 | 符号检验 p | 组合符号翻转 p | 折符号翻转 p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for j in range(2):
        for k, point in enumerate(POINTS):
            t = tests[j, 2, k]
            p.append(f"| {LABELS[j]} | {point} | {t['improvement']:+.4f} | "
                     f"[{t['bootstrap_lo']:+.4f}, {t['bootstrap_hi']:+.4f}] | "
                     f"{t['combo_wins']}/20 | {t['combo_median_improvement']:+.4f} | "
                     f"{t['sign_p']:.4g} | {t['paired_flip_p']:.4g} | {t['fold_flip_p']:.4g} |")
    p += [
        "",
        f"**推断边界。** 20 个组合只涉及 {len(counts)} 种成分。{first[0]} 出现 {first[1]} 次，"
        f"{second[0]} 出现 {second[1]} 次。组合共享成分、训练数据与对照，训练种子也复用同一批测试孔。"
        "把组合当成独立单位会低估相关性带来的不确定性。仅有三折时，整折翻转只能产生 8 种排列，"
        "最小双侧 p 为 0.25。所有区间和未校正的 p 值均作探索性描述，不宜外推到独立实验。",
        "",
        f"分层 bootstrap 固定三折，分别在各折内有放回抽取 6、7、7 个组合，同步保留所有方法与预算，"
        f"抽取 {BOOT:,} 次，随机种子 {SEED}，报告 2.5% 和 97.5% 分位数。符号检验按组合统计正负，"
        "剔除平局后做双侧精确二项检验。组合符号翻转检验枚举 2²⁰ 个配对差符号，保留折等权权重，"
        "用绝对均值差计算双侧 p。折符号翻转将同折差值整体变号。三种检验都依赖相应单位的独立性或交换性。",
        "",
        "## 结果对划分和成分有多敏感",
        "",
        "以下各列均为 AUC 差。剔除操作只改变汇总范围，使用原有预测，不重新训练模型。",
        "",
        "| 汇总范围 | 组合数 | 加性 − Devo | 加性 − CellFlow | CellFlow − Devo |",
        "|---|---:|---:|---:|---:|",
    ]
    for scope, rows in (("只看第", byfold), ("去掉第", omit)):
        for row in rows:
            p.append(f"| {scope} {row['label']} 折 | {row['n_kept']} | {row[delta]:+.4f} | "
                     f"{row[cf_delta]:+.4f} | {row[direct]:+.4f} |")
    p += [
        "",
        f"三个折中第 1 折贡献了 Devo 对加性基线总改善的 "
        f"{byfold[0][delta]/3/main['improvement']:.1%}。若 20 个组合直接等权，平均改善为 "
        f"{main['combo_mean_improvement']:+.4f}，主分析的折等权改善为 {main['improvement']:+.4f}。",
        "",
        f"逐一排除含某个成分的全部测试组合后，其余组合先折内平均再折间等权。Devo 相对加性基线的改善"
        f"介于 {mincomp[delta]:+.4f}（去掉 {mincomp['label']}）和 {maxcomp[delta]:+.4f}（去掉 "
        f"{maxcomp['label']}）之间。这检验了少数共享成分的影响，无法说明对训练时从未出现的成分也有效。",
        "",
        f"逐组合看，最大改善出现在 {extremes[-1]['combination']}（{extremes[-1][delta]:+.4f}），"
        f"最大退步出现在 {extremes[0]['combination']}（{extremes[0][delta]:+.4f}）。"
        "差值衡量预测误差，无法据此判定药效或协同作用。",
        "",
        "## 20 个留出组合",
        "",
        "| 折 | 组合 | 加性 AUC | Devo AUC | CellFlow AUC | 加性 − Devo | 加性 − CellFlow |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in combos:
        p.append(f"| {r['fold']} | {r['combination']} | {r['affine_auc']:.4f} | "
                 f"{r['devo_auc']:.4f} | {r['cellflow_auc']:.4f} | {r[delta]:+.4f} | {r[cf_delta]:+.4f} |")
    p += ["", "## 复核与数据", "",
          "三次训练按相同划分汇总，AUC 依次为 " +
          "，".join(f"{LABELS[j]} " + " / ".join(f"{v:.4f}" for v in by_rep[j, :, 0]) for j in range(2)) + "。",
          "",
          "从归档中读取 18 次运行的逐组合误差，重算每折曲线和 AUC，并核对主表、种子均值与基线。"
          "此次复核使用已保存的评分，没有从原始细胞矩阵重新评分。",
          "",
          "[逐组合分数](combinations.csv) · [三次训练明细](seed_scores.csv) · "
          "[配对比较](comparisons.csv) · [剔除敏感性](sensitivity.csv) · [核对记录](checks.json)",
          ""]
    (OUT / "README.md").write_text("\n".join(p), encoding="utf-8")


def main():
    names, folds, cube, seeds = read()
    OUT.mkdir(parents=True, exist_ok=True)
    write("seed_scores.csv", seeds)
    counts, combos, sensitivity = make_tables(names, folds, cube)
    tests = stats(cube.mean(2), folds)
    write("comparisons.csv", list(tests.values()))
    report(names, folds, cube, tests, counts, combos, sensitivity)
    check = dict(verification="PASS", runs=18, combinations=len(names),
                 combinations_by_fold=[int((folds == f).sum()) for f in FOLDS],
                 components=dict(counts), training_replicates=3, bootstrap_samples=BOOT,
                 bootstrap_seed=SEED, precision=TOL, source="results_full/evidence.json",
                 inputs_sha256={name: hashlib.sha256((SRC/name).read_bytes()).hexdigest()
                                for name in ("evidence.json", "summary.csv")},
                 max_baseline_gap_after_support=float(np.abs(cube[:, 2, :, 2:] - cube[:, 3, :, 2:]).max()),
                 scores={m: dict(zip(METRICS, row)) for m, row in zip(MODELS, average(cube.mean(2), folds))})
    (OUT/"checks.json").write_text(json.dumps(check, indent=2, allow_nan=False), encoding="utf-8")
    print("O08 verified", json.dumps(check["scores"], allow_nan=False))


if __name__ == "__main__":
    main()
