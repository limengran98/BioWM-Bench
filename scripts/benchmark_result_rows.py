"""Read accepted benchmark metrics and the remaining frozen evaluation specifications."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean, stdev

from scripts.compare_verified_persistence import comparison_rows
from scripts.run_acp2_h100 import M07_FOLDS, m07_accepted, m07_missing, m07_trials
from scripts.summarize_a4_paired_reveal import summarize as summarize_a4
from stage_cci_followup_index import published_index, replays


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RECEIPTS = DOCS / "benchmark-index"
ABLATIONS = DOCS / "forecast-information"
TASKS = {
    "A1": ("同细胞轨迹预测", "nMAE ↓"),
    "A2": ("真实时钟群体预测", "能量距离 ↓"),
    "A3": ("同细胞历史到蛋白终点", "nMAE ↓"),
    "A4": ("同一起点更新观测", "揭示后 nMAE ↓"),
    "B": ("干预泛化", "预算 AUC ↓"),
    "C": ("固定反馈", "查询预算 AUC ↓"),
    "D": ("已测候选离线回放", "终轮能量距离 ↓ / 确认命中 ↑"),
}
KNOWN_B_SETTINGS = {
    "unseen_guide_at_later_time": "未见目标、跨重复",
    "pulse_same_harvest": "同终点、不同刺激时长",
    "known_genetic_target_cross_pool": "已知目标、跨采集池",
    "b-whole-v1": "未见靶点留出",
    "controlled_public_go": "未见靶点留出、公开 GO",
    "controlled_from_scratch": "未见组合、从头拟合",
    "combo_endpoint_heldout_combination": "未见组合留出",
    "known_condition_plate_all_eligible_v1": "已见条件、全覆盖板留出",
    "known_condition_plate_pilot_v1": "已见条件、原板留出子集",
    "controlled_heldout_donor": "已见条件、供体留出",
}


@dataclass
class Result:
    task: str
    source: str
    method: str
    setting: str
    metric: str
    folds: int
    status: str
    variant: str = ""
    value: float | None = None
    reference: str = ""
    reference_value: float | None = None
    difference: float | None = None
    difference_sd: float | None = None
    wins: int | None = None
    model_sd: float | None = None
    note: str = ""
    run: Path | None = None
    replay: Path | None = None
    ref_evidence: Path | None = None


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def latest_result_index(payload):
    shared = payload / "runs/index"
    try:
        commit, published = published_index(payload)
    except (OSError, ValueError, KeyError, TypeError):
        return shared
    if replays(shared) < published:
        return payload.parent / "published-index" / commit
    return shared


def records(runs, index=None):
    index = index if index is not None else runs / "index"
    for row in read_csv(index / "data-task-method.csv"):
        if row["execution_status"] == "replayed":
            for evidence in json.loads(row["run_evidence"]):
                if not evidence["replay"]:
                    raise ValueError(f"Missing replay in {evidence['run']}")
                yield row, evidence


def fold_documents(runs, evidence):
    folds = {int(re.search(r"fold-(\d+)\.metrics\.json$", name)[1]): read_json(runs / name)
             for name in evidence["metrics"]}
    if len(folds) != evidence["folds"]:
        raise ValueError(f"Wrong number of metrics files for {evidence['run']}")
    return folds


def fill(row, models, references, label, *, higher=False, note="", reference_path=None):
    if models.keys() != references.keys() or len(models) != row.folds:
        raise ValueError(f"Unpaired folds for {row.source} {row.task} {row.method}")
    for value in (*models.values(), *references.values()):
        if not isfinite(value):
            raise ValueError(f"Nonfinite score for {row.run}")
    differences = [(models[key] - references[key]) * (1 if higher else -1) for key in models]
    row.value, row.reference_value = mean(models.values()), mean(references.values())
    row.reference = label
    row.difference = mean(differences)
    row.difference_sd = stdev(differences) if len(differences) > 1 else None
    row.wins = sum(value > 0 for value in differences)
    row.model_sd = stdev(models.values()) if len(models) > 1 else None
    row.note, row.ref_evidence = note, reference_path
    return row


def keyed(documents, extract):
    return {key: extract(value) for key, value in documents.items()}


def budget_auc(document, method):
    if "scores" in document:
        return document["scores"][method]["budget_auc"]
    values = document.get("mean_budget_auc", document.get("budget_auc"))
    return values[method] if isinstance(values, dict) else values


def a3_reference(payload):
    for folder in ("a3-paired-baselines-h100-v1", "a3-paired-baselines-v1"):
        ref = payload / "pilot-runs/S09" / folder
        if (ref / "run-spec.json").is_file():
            yield ref


def task_b(row, metrics):
    model = keyed(metrics, lambda doc: budget_auc(doc, row.method))
    if row.source == "O03":
        path = RECEIPTS / "o03-b-all-methods-comparison.json"
        ref = {d["fold"]: d["budget_auc"] for d in read_json(path)["methods"]["matched_control"]["fold_scores"]}
        return fill(row, model, ref, "匹配对照", reference_path=path,
                    note="每个重复方向的三个折共享采集库。")
    if row.source == "O09":
        expanded = row.variant == "known_condition_plate_all_eligible_v1"
        if expanded:
            path = RECEIPTS / "tahoe-b-all-eligible-reference.json"
            ref = {int(k.removeprefix("plate")): v["scores"]["matched_vehicle"]["budget_auc"]
                   for k, v in read_json(path)["folds"].items()}
        else:
            path = RECEIPTS / ("tahoe-b-cpa.json" if row.method == "B11" else "tahoe-b-state.json")
            ref = {int(k.removeprefix("plate")): v["matched_vehicle"]
                   for k, v in read_json(path)["folds"].items()}
        return fill(row, model, ref, "同细胞系 DMSO", reference_path=path,
                    note="全覆盖协议与原子集共享部分查询组，分别报告。")
    return fill(row, model, keyed(metrics, lambda d: budget_auc(d, "mean")), "训练均值",
                reference_path=row.run)


def formal_results(payload, index=None):
    runs = payload / "runs"
    index = index if index is not None else runs / "index"
    paired = defaultdict(list)
    for task, source, method, fold, _, model, ref, run, _, ref_run in comparison_rows(runs, index):
        paired[run, method].append((int(fold), model, ref, ref_run))
    reveals = {(r["run"], r["method"]): r for r in summarize_a4(runs, index)["comparisons"]}
    c_ref = RECEIPTS / "tahoe-c-feedback.json"
    dmso_c = {int(k.removeprefix("plate")): v["scores"]["matched_vehicle"]["frozen"]["query_budget_auc"]
              for k, v in read_json(c_ref)["folds"].items()}
    dmso_d = {int(k.removeprefix("plate")): v["scores"]["matched_vehicle"]["frozen"]["points"][0]["query_energy"]
              for k, v in read_json(c_ref)["folds"].items()}
    for record, ev in records(runs, index):
        task, source, method, variant = record["task"], record["source_id"], record["method_id"], ev["variant"]
        setting = {"A1": "冻结轨迹留出", "A2": "原登记协议", "A3": "三整重复留出",
                   "A4": "同起点实测观测揭示", "C": "累计残差校正", "D": "优先覆盖 vs 随机次序"}.get(task)
        if task == "A4" and source == "S02":
            setting = "同起点揭示最近五帧"
        if task == "A3" and method == "B07":
            setting = "三整重复留出，固定步长"
        if task == "B":
            setting = KNOWN_B_SETTINGS[variant]
            if source == "O07" and method == "B12":
                setting += "，默认 GO 图" if "default-go" in ev["run"] else "，匹配 GO 图"
        metric = {"C": "校正后查询预算 AUC ↓", "D": "预算 16 查询能量距离 ↓"}.get(task, TASKS[task][1])
        row = Result(task, source, method, setting, metric, ev["folds"], "独立复跑已验收", variant,
                     run=runs / ev["run"], replay=runs / ev["replay"])
        if task in ("A1", "A2"):
            values = paired[ev["run"], method]
            ref = runs / values[0][3]
            different = task == "A2" and source in {"O01", "O02", "O04", "O06"} and method in {"B11", "B13"}
            yield fill(row, {fold: score for fold, score, _, _ in values},
                       {fold: score for fold, _, score, _ in values}, "持久性",
                       note="原协议中模型与参照起点不同。见同起点复核。" if different else "",
                       reference_path=ref)
            continue
        if task == "A4":
            result = reveals[ev["run"], method]
            values = result["folds"]
            before = mean(v["model_nmae"]["frozen"] for v in values.values())
            after = mean(v["model_nmae"]["updated"] for v in values.values())
            p_before = mean(v["persistence_nmae"]["frozen"] for v in values.values())
            yield fill(row, keyed(values, lambda d: d["model_nmae"]["updated"]),
                       keyed(values, lambda d: d["persistence_nmae"]["updated"]), "揭示后持久性",
                       note=f"揭示前模型 {before:.5g}、持久性 {p_before:.5g}。模型揭示收益 {before-after:.5g}。",
                       reference_path=runs / result["reference_run"])
            continue
        metrics = fold_documents(runs, ev)
        if task == "A3":
            expected = read_json(runs / ev["frozen_protocol"])["baseline_protocol_sha256"]
            ref = next(path for path in a3_reference(payload)
                       if sha256((path / "run-spec.json").read_bytes()).hexdigest() == expected)
            values = {key: read_json(ref / f"fold-{key}.metrics.json") for key in metrics}
            baseline = {key: mean(x["normalized_mae"]["training_median"] for x in d["markers"].values())
                        for key, d in values.items()}
            yield fill(row, keyed(metrics, lambda d: d["fold_nmae"][method]), baseline,
                       "训练中位数", reference_path=ref)
        elif task == "B":
            yield task_b(row, metrics)
        elif task == "C":
            frozen = mean(d["scores"]["frozen"]["query_budget_auc"] for d in metrics.values())
            yield fill(row, keyed(metrics, lambda d: d["scores"]["cumulative_residual"]["query_budget_auc"]),
                       dmso_c, "固定 DMSO", note=f"同模型冻结查询 AUC {frozen:.6f}。", reference_path=c_ref)
        elif task == "D":
            model = keyed(metrics, lambda d: d["coverage_first"]["points"][-1]["query_energy"])
            random = keyed(metrics, lambda d: d["random_order"]["points"][-1]["query_energy"])
            yield fill(row, model, random, "随机次序（同模型）",
                       note=f"固定 DMSO {mean(dmso_d.values()):.6f}。两个排序均使用 16 次揭示。",
                       reference_path=c_ref)
        else:
            raise ValueError(f"Unknown accepted task {task}")


def pending_results(plan, jobs, completed_keys):
    payload = plan.payload
    for case in plan.cases:
        key = ("A1", case.source, case.method)
        if key not in completed_keys:
            all_folds = [f for f in plan.folds if f.case == case]
            counts = Counter(f.phase for f in all_folds if f.has_artifacts(plan.directory(f)))
            n = len(all_folds) // 2
            yield Result(*key, "冻结轨迹留出", "nMAE ↓", n,
                         f"首跑 {counts['primary']}/{n}，复跑 {counts['replay']}/{n}",
                         run=case.directory(plan.runs, "primary"))
    if ("A1", "M07", "B07") not in completed_keys:
        counts = {lane: len(M07_FOLDS) - len(m07_missing(path)) for lane, path in m07_trials(payload).items()}
        n = len(M07_FOLDS)
        status = ("已验收，待写入索引" if m07_accepted(payload)
                  else f"首跑 {counts['primary']}/{n}，复跑 {counts['replay']}/{n}")
        yield Result("A1", "M07", "B07", "七采集日留出", "nMAE ↓", n, status,
                     run=m07_trials(payload)["primary"])
    for job in jobs:
        if ("A4", job.source, "B07") not in completed_keys:
            n = sum(job.scored(fold) for fold in job.folds)
            status = "已验收，待写入索引" if job.accepted else f"评分对 {n}/{job.count}"
            yield Result("A4", job.source, "B07", "同起点实测观测揭示", "揭示后 nMAE ↓",
                         job.count, status)


def ablation_results():
    def row(task, source, model, setting, metric, n, path):
        return Result(task, source, model, setting, metric, n, "独立复跑已核验", run=path)

    path = ABLATIONS / "a1-folds.csv"
    groups = defaultdict(dict)
    for d in read_csv(path):
        groups[d["source_id"], d["arm"]][d["fold"]] = float(d["nmae"])
    for source in ("M05", "S04"):
        history, last = groups[source, "history"], groups[source, "last_frame"]
        yield fill(row("A1", source, "B03", "完整历史 vs 仅末帧", "nMAE ↓", len(history), path),
                   history, last, "仅末帧", note=f"持久性 {mean(groups[source, 'persistence'].values()):.6f}。")

    path = ABLATIONS / "followup/a1-s02-factorial-folds.csv"
    data = {d["fold"]: d for d in read_csv(path)}
    for arm, ref, label, metric, ref_label in (
        ("history", "last_frame", "隐藏计划时增加历史", "nMAE ↓", "仅末帧"),
        ("history_and_schedule", "last_frame_and_schedule", "已知计划时增加历史", "nMAE ↓", "仅末帧与计划"),
        ("last_frame_and_schedule", "last_frame", "仅末帧时增加计划", "nMAE ↓", "仅末帧"),
        ("history_and_schedule", "history", "完整历史时增加计划", "nMAE ↓", "仅完整历史"),
        ("peak_mae_history_and_schedule_minutes", "peak_mae_last_frame_and_schedule_minutes",
         "已知计划时增加历史", "峰时 MAE（分钟）↓", "仅末帧与计划"),
    ):
        yield fill(row("A1", "S02", "B03", label, metric, len(data), path),
                   keyed(data, lambda d: float(d[arm])), keyed(data, lambda d: float(d[ref])), ref_label)

    latest = set()
    for name in ("a2-folds.csv", "o04-o06-a2-folds.csv"):
        path = ABLATIONS / name
        groups = defaultdict(dict)
        for d in read_csv(path):
            groups[d["source_id"], d["method"], d["anchor"]][d["target_minute"]] = d
        for (source, method, anchor), data in sorted(groups.items()):
            label = {"first": "同用首个快照", "latest": "同用最近可见快照"}[anchor]
            if anchor == "latest":
                latest.add((source, method))
            yield fill(row("A2", source, method, label, "能量距离 ↓", len(data), path),
                       keyed(data, lambda d: float(d["model_energy_distance"])),
                       keyed(data, lambda d: float(d["persistence_energy_distance"])),
                       "同起点持久性", note="每个目标的 32 次抽样已在逐折数据中汇总。")

    path = RECEIPTS / "a2-matched-origin-summary.json"
    for source, entry in read_json(path)["sources"].items():
        for method, result in entry["methods"].items():
            if (source, method) in latest:
                continue
            data = {d["fold"]: d for d in result["folds"]}
            label = {"M04": "同用各井首个实测帧", "O03": "同用查询重复的 6 小时快照"}.get(
                source, "同用最近可见快照")
            yield fill(row("A2", source, method, label, "能量距离 ↓", len(data), path),
                       keyed(data, lambda d: d["model_energy_distance"]),
                       keyed(data, lambda d: d["persistence_energy_distance"]), "同起点持久性")

    for name in ("a2-state-folds.csv", "o04-o06-state-folds.csv"):
        path = ABLATIONS / "followup" / name
        groups = defaultdict(dict)
        for d in read_csv(path):
            groups[d["source_id"]][d["target_minute"]] = d
        for source, data in sorted(groups.items()):
            yield fill(row("A2", source, "B13", "最近快照固定，多起点拟合", "能量距离 ↓", len(data), path),
                       keyed(data, lambda d: float(d["state_multi_origin_fit"])),
                       keyed(data, lambda d: float(d["state_first_origin_fit"])), "单起点拟合",
                       note=f"同起点持久性 {mean(float(d['persistence']) for d in data.values()):.6f}。")

    path = RECEIPTS / "tahoe-d-discovery-acceptance.json"
    data = read_json(path)["folds"]
    orders = [{plate: next(p["confirmed_hits"] for p in d["orders"][choice]["points"] if p["budget"] == 16)
               for plate, d in data.items()} for choice in ("fit_rank", "random")]
    yield fill(row("D", "O09", "训练板排序", "发现回放，预算 16（8 个候选）", "每板确认命中数 ↑", len(data), path),
               *orders, "随机次序", higher=True,
               note=f"累计确认命中 {sum(orders[0].values())} 对 {sum(orders[1].values())}，集中在一块板。")
