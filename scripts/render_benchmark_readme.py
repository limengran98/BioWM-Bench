"""Format the live results README from the same evidence as the workbook."""

from collections import Counter
from hashlib import sha256
import os
from urllib.parse import quote

from scripts.benchmark_result_rows import (
    ROOT, TASKS, ablation_results, formal_results, pending_results, read_json,
)


README = "README-RESULTS.md"


def markdown_cell(cell):
    if isinstance(cell, tuple):
        return f"[{cell[0]}]({cell[1]})"
    return str(cell).replace("|", r"\|").replace("\n", " ")


def markdown_table(headers, rows):
    yield "| " + " | ".join(map(markdown_cell, headers)) + " |"
    yield "| " + " | ".join("---" for _ in headers) + " |"
    for row in rows:
        yield "| " + " | ".join(map(markdown_cell, row)) + " |"


def number(value, *, signed=False):
    if value is None:
        return ""
    return format(value, "+.6g" if signed else ".6g")


class ResultsReadme:
    def __init__(self, plan, jobs):
        self.plan = plan
        self.jobs = tuple(jobs)
        self.store = plan.payload.parent
        self.signature = None
        self.sources = self.catalog("datasets", "sources")
        self.methods = self.catalog("methods", "methods")

    @staticmethod
    def catalog(name, key):
        items = read_json(ROOT / f"configs/{name}.json")[key]
        return {row["id"]: row["name"] for row in items}

    def index_signature(self, index):
        names = ("data-task-method.csv", "simple-references.csv")
        return index, *(sha256((index / name).read_bytes()).digest() for name in names)

    def evidence(self, path, label):
        if path is None:
            return ""
        summary = path / "summary.json"
        if path.is_dir() and summary.exists():
            path = summary
        return f"[{label}]({quote(os.path.relpath(path, self.store))})"

    def full_row(self, row):
        return (
            f"{row.source} {self.sources[row.source]}",
            f"{row.method} {self.methods[row.method]}" if row.method in self.methods else row.method,
            row.setting, row.metric, number(row.value), row.reference, number(row.reference_value),
            number(row.difference, signed=True), number(row.difference_sd),
            f"{row.wins}/{row.folds}", row.note,
            " · ".join(self.evidence(path, name) for path, name in
                       ((row.run, "结果"), (row.replay, "复跑"), (row.ref_evidence, "参照")) if path is not None),
        )

    def result_table(self, rows):
        headers = ("来源", "方法", "评测设置", "指标", "方法均值", "参照", "参照均值", "配对优势",
                   "优势折间 SD", "胜出折数", "说明", "证据")
        ordered = sorted(rows, key=lambda row: (row.task, row.source, row.method, row.setting))
        return list(markdown_table(headers, map(self.full_row, ordered)))

    def update_results(self, index, signature):
        formal = list(formal_results(self.plan.payload, index))
        extra = list(ablation_results())
        details = ["## 已验收逐项结果", ""]
        formal_by_task = {task: [row for row in formal if row.task == task] for task in TASKS}
        for task, (name, _) in TASKS.items():
            rows = formal_by_task[task]
            details.extend((f"<details><summary>{task} {name}（{len(rows)} 项）</summary>", "",
                            *self.result_table(rows), "", "</details>", ""))
        details.extend(("## 补充对照", "",
                        f"<details><summary>消融、同起点核验与发现回放（{len(extra)} 项）</summary>", "",
                        *self.result_table(extra), "", "</details>"))
        if self.index_signature(index) != signature:
            raise OSError("The formal index changed while building the results README")
        self.formal_by_task = formal_by_task
        self.details = details
        self.extra = extra
        self.keys = {(row.task, row.source, row.method) for row in formal}
        self.formal_count = len(formal)
        self.source_count = len({row.source for row in formal})
        self.signature = signature

    def overview_rows(self, pending):
        waiting = Counter(row.task for row in pending)
        matched = [r for r in self.extra if r.reference == "同起点持久性" and r.setting != "同用首个快照"]
        for task, (name, metric) in TASKS.items():
            rows = self.formal_by_task[task]
            wins = sum(row.difference > 0 for row in rows)
            result = f"{wins}/{len(rows)} 项的折均分数优于表中匹配参照"
            if task == "A2":
                result = f"同起点 {sum(row.difference > 0 for row in matched)}/{len(matched)} 项优于持久性"
            if task == "B":
                result = "各来源在其冻结协议内比较"
            if task == "C":
                result = "校正后 CPA 与 State 的误差均高于固定 DMSO"
            if task == "D":
                result = "优先覆盖改善 CPA 的终轮误差，State 的终轮均值略有上升"
            yield (task, name, metric, len({row.source for row in rows}), len(rows), waiting[task], result)

    def render(self, summary, active, now, interval, index=None):
        index = index if index is not None else self.plan.runs / "index"
        signature = self.index_signature(index)
        if signature != self.signature:
            self.update_results(index, signature)
        pending = sorted(pending_results(self.plan, self.jobs, self.keys),
                         key=lambda row: (row.task, row.source, row.method))
        updated = f"{now:%Y-%m-%d %H:%M:%S} 北京时间 · 文件每 {interval} 秒更新"
        content = ["# BioWM-Bench 实时结果", "", updated, "", f"**{summary}**", "",
                   f"正式验收 **{self.formal_count} 项**，覆盖 **{self.source_count} 个来源**。"
                   f"已排定待验收 **{len(pending)} 项**。", "",
                   "一项正式结果对应来源、任务、方法及协议。H100 队列按训练折和双路评分对计进度。", "",
                   "## 总体结果", "",
                   *markdown_table(("任务", "评测问题", "主要指标", "来源数", "已验收", "待验收", "结果摘要"),
                                   self.overview_rows(pending)),
                   "", "## 待验收结果", ""]
        if pending:
            content.extend(markdown_table(("任务", "来源", "方法", "计划折数", "当前进度", "方法均值", "参照均值"),
                                          ((row.task, row.source, row.method, row.folds, row.status, "", "")
                                           for row in pending)))
        else:
            content.append("已排定的结果均已验收。")
        content.extend(("", "## 当前任务", "",
                        *markdown_table(("队列", "任务", "最新进度", "日志更新时间", "证据"),
                                        ((queue, name, status, time, log)
                                         for queue, name, _, status, time, log in active)),
                        "", "配对优势为正表示该折比较口径下方法占优。SD 为留出折间样本标准差。", "",
                        *self.details, "",
                        self.evidence(index / "data-task-method.csv", "正式逐任务索引") + " · "
                        "[实时算力和逐折状态](H100-LIVE-PROGRESS.html)", ""))
        return "\n".join(content)
