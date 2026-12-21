"""Refresh the live results README and H100 progress tables from shared evidence."""

import argparse
from collections import Counter
import csv
from datetime import datetime
from html import escape
from pathlib import Path
import re
import sys
from time import sleep
from zoneinfo import ZoneInfo

from acquire_share import atomic_text
from audit_acp_fit_usage import PROGRESS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_result_rows import latest_result_index
from scripts.render_benchmark_readme import README, ResultsReadme, markdown_cell, markdown_table
from run_acp_h100 import Plan, STORE, lock_file, valid_ready
from run_acp2_h100 import LANES, M07_FOLDS, a4_jobs, m07_missing, m07_trials
from watch_cci_acceptance import read_receipt


SHANGHAI = ZoneInfo("Asia/Shanghai")
INTERVAL = 30
REPORT = "H100-LIVE-PROGRESS"
LOCK = STORE / ".h100-live-progress.lock"
INFERENCE = re.compile(r"(\w+) (B\d+) fold (\d+) held-out inference: ([\d,]+)/([\d,]+) windows")
FITTING = re.compile(r"(\w+) (B\d+) fold (\d+)(?:/\d+)? fitting ([\d,]+) windows")
QUEUES = (("四卡 ACP", 4, "acp4-status.json", 180), ("双卡 ACP", 2, "acp2-status.json", 120),
          ("CCI 单卡接续", 1, "cci-acp4-recovery-status.json", 60))
CELL_STATUSES = {
    "completed": "已验收",
    "ready_task_pending_run": "已建任务，待完成首跑与验收",
    "replay_pending": "首跑已完成，待独立复跑与验收",
    "source_audit_pending": "缺来源审计证据",
    "subset_audit_pending": "缺子集审计证据",
    "download_blocked": "缺正式数据归档",
    "incompatible": "现有任务与方法不适用",
}
EXECUTION_UNIT = "A1 每个首跑折或复跑折计一项，A4 每折的两路评分合计一项。整组验收在执行结果齐全后进行。"


def timestamp(path):
    return datetime.fromtimestamp(path.stat().st_mtime, SHANGHAI).strftime("%m-%d %H:%M:%S")


def log_progress(log):
    if not log.is_file():
        return "等待运行日志", "—"
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 16384))
        tail = stream.read().replace(b"\0", b"").decode(errors="replace")
    tail = tail.rsplit("\nACP device ", 1)[-1].rsplit("\nSTART ", 1)[-1]
    for line in reversed(tail.splitlines()):
        if match := INFERENCE.match(line):
            return f"第 {match[3]} 折留出推理 {match[4]}/{match[5]} 窗口", timestamp(log)
        if match := PROGRESS.match(line):
            fold, finished, done, total = match.groups()[2:6]
            percent = 100 * int(done.replace(",", "")) / int(total.replace(",", ""))
            phase = "拟合完成，待评分落盘" if finished else "训练"
            return f"第 {fold} 折 {phase} {done}/{total} 步（{percent:.1f}%）", timestamp(log)
        if match := FITTING.match(line):
            return f"第 {match[3]} 折已启动，{match[4]} 个拟合窗口", timestamp(log)
    return "已派发，等待阶段日志", timestamp(log)


def queue_state(path, now, timeout):
    state = read_receipt(path)
    if not state:
        return state, "暂无回执", "—"
    updated = datetime.fromisoformat(state["updated_utc"]).astimezone(SHANGHAI)
    age = (now - updated).total_seconds()
    status = state["status"]
    if status == "running":
        label = "在线" if -15 <= age <= timeout else "心跳过期"
    else:
        label = {"completed": "已完成", "stopped": "已退出"}.get(status, status)
    return state, label, updated.strftime("%m-%d %H:%M:%S")


def fold_list(folds):
    return "、".join(str(fold) for fold in folds) or "—"


def active_row(store, label, worker, known, jobs):
    name = worker.get("fold") or worker["job"]
    if name in known:
        log = known[name].staging(store / "acp4-folds") / "training.log"
    else:
        log = store / "acp2-logs" / f"{name.replace('/', '-')}.log"
    if name in jobs:
        state = read_receipt(jobs[name].state_file)
        fold = f"第 {state['fold']} 折" if state.get("fold") is not None else ""
        phase = state.get("status", state.get("state"))
        labels = {"scoring": "评分", "waiting_for_a1": "已启动，核对 A1 输入",
                  "waiting_for_a1_acceptance": "等待 A1 正式验收", "accepted": "已验收", "verified": "已验收"}
        detail = labels.get(phase, "已派发") if state.get("pid") == worker["pid"] else "已派发"
        progress, time = f"{fold}{detail}", timestamp(log) if log.is_file() else "—"
    else:
        progress, time = log_progress(log)
    return (label, name, str(worker["pid"]), progress, time,
            ("日志", log.relative_to(store).as_posix()) if log.is_file() else "—")


def a1_rows(plan, missing, trials):
    for case in plan.cases:
        expected = {fold.number for fold in plan.folds if fold.case == case}
        remaining = [sorted(f.number for f in missing if f.case == case and f.phase == lane) for lane in LANES]
        counts = [f"{len(expected) - len(lane)}/{len(expected)}" for lane in remaining]
        yield (f"{case.source} {case.method}", *counts, *(fold_list(lane) for lane in remaining))
    pending = list(trials.values())
    count = len(M07_FOLDS)
    yield ("M07 B07", *(f"{count - len(lane)}/{count}" for lane in pending), *(fold_list(lane) for lane in pending))


def matrix_rows(cells):
    for status in dict.fromkeys((*CELL_STATUSES, *cells)):
        sources = cells.get(status, Counter())
        detail = "—"
        if sources and status not in {"completed", "incompatible"}:
            detail = "、".join(f"{source}（{count}）" for source, count in sorted(sources.items()))
        yield (CELL_STATUSES.get(status, status), str(sources.total()), detail)


def snapshot(plan, jobs, now, index=None):
    store = plan.payload.parent
    index = (index if index is not None else plan.runs / "index") / "source-method-progress.csv"
    cells = {}
    with index.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            cells.setdefault(row["status"], Counter())[row["source_id"]] += 1
    matrix_size = sum(sources.total() for sources in cells.values())
    missing = plan.missing()
    trials = {lane: m07_missing(path) for lane, path in m07_trials(plan.payload).items()}
    scoring = {job.name: ([] if job.accepted else [fold for fold in job.folds if not job.scored(fold)])
               for job in jobs.values()}
    allocation_rows, active, owned, expired = [], [], set(), set()
    acp2_full = False
    known = {fold.name: fold for fold in plan.folds}
    for label, cards, filename, timeout in QUEUES:
        state, label_state, last = queue_state(store / filename, now, timeout)
        workers = state.get("workers", {})
        supplementary = {}
        if cards == 4 and label_state == "在线":
            auxiliary, auxiliary_state, _ = queue_state(store / "acp4-idle-status.json", now, timeout)
            if (auxiliary_state == "在线" and auxiliary.get("host") == state.get("host")
                    and auxiliary.get("coordinator_pid") == state.get("pid")):
                supplementary = {gpu: worker for gpu, worker in auxiliary["workers"].items() if gpu not in workers}
        current = f"{len(workers) + len(supplementary)}/{cards}" if label_state == "在线" else "—"
        allocation_rows.append((label, label_state, current, last, ("状态", filename)))
        if label_state == "在线":
            if cards == 2:
                acp2_full = len(workers) >= cards
            active.extend(active_row(store, label, worker, known, jobs) for worker in workers.values())
            active.extend(active_row(store, "四卡补跑", worker, known, jobs) for worker in supplementary.values())
            owned.update(worker.get("fold") or worker["job"] for worker in (*workers.values(), *supplementary.values()))
            expired.update(state.get("exhausted", []))
    handoff = read_receipt(store / "cci-acp2-drain.json")
    cci = "交接完成" if handoff.get("status") == "drained" else "等待交接"
    allocation_rows.append(("CCI 原队列", cci, "—", "—", ("回执", "cci-acp2-drain.json")))
    blockers = []
    for fold in missing:
        if fold.name in expired and fold.name not in owned:
            reason = ("已备好重跑，等待原队列释放"
                      if valid_ready(fold, plan, store / "acp4-folds", (), {}) else "重试耗尽，待核对")
            blockers.append((fold.name, reason))
    blockers.extend((name, "等待 CCI 释放归属") for name in handoff.get("reserved", {}))
    a4_rows = []
    for job in jobs.values():
        todo = scoring[job.name]
        ready = job.ready()
        if job.accepted:
            state = "已验收"
        elif job.name in owned:
            state = "评分中"
        elif ready:
            available = fold_list(fold for fold in ready if isinstance(fold, int))
            state = f"可派发第 {available} 折" if available != "—" else "等待整组验收派发"
            if acp2_full:
                state += "，等双卡空位"
        else:
            state = "等待两路 A1 产物"
        a4_rows.append((job.source, f"{job.count - len(todo)}/{job.count}", fold_list(todo), state))
    a1_total = len(plan.folds) + len(M07_FOLDS) * len(trials)
    a1_remaining = len(missing) + sum(map(len, trials.values()))
    a4_total = sum(job.count for job in jobs.values())
    a4_remaining = sum(map(len, scoring.values()))
    total = a1_total + a4_total
    remaining = a1_remaining + a4_remaining
    completed = total - remaining
    cci_active = sum(row[0] == "CCI 单卡接续" for row in active)
    summary = (f"本轮 H100 实验总进度 {completed}/{total} 项（ACP 排程，{completed / total:.1%}），剩 {remaining} 项"
               f" · A1 首跑与复跑 {a1_total - a1_remaining}/{a1_total} 折"
               f" · A4 双路评分 {a4_total - a4_remaining}/{a4_total} 对"
               f" · ACP 已派发 {len(active) - cci_active}/6 张 H100")
    if cci_active:
        summary += f" · CCI 接续 {cci_active} 张 H100"
    tables = [
        ("算力与心跳", ("队列", "状态", "已派发 H100", "最近心跳", "证据"), allocation_rows),
        ("当前任务", ("队列", "任务", "PID", "最新进度", "日志更新", "证据"),
         active or [("—", "ACP 排程暂无活跃任务", "—", "—", "—", "—")]),
        ("A1 逐组落盘", ("来源与方法", "首跑", "独立复跑", "待首跑折", "待复跑折"),
         list(a1_rows(plan, missing, trials))),
        ("A4 独立评分", ("来源", "已齐评分对", "待补折", "状态"), a4_rows),
    ]
    if blockers:
        tables.append(("待恢复与交接", ("任务", "当前原因"), blockers))
    tables.append((f"正式索引覆盖 {cells.get('completed', Counter()).total()}/{matrix_size} 格",
                   ("正式索引状态", "格数", "待处理来源（格数）"), list(matrix_rows(cells))))
    return summary, tables


def html_cell(cell):
    if isinstance(cell, tuple):
        return f'<a href="{escape(cell[1], quote=True)}">{escape(cell[0])}</a>'
    return escape(cell)


def render(store, summary, tables, now, interval, index_dir=None):
    title = "BioWM-Bench 实时进度"
    updated = f"{now.strftime('%Y-%m-%d %H:%M:%S')} 北京时间 · 每 {interval} 秒更新"
    index_dir = index_dir if index_dir is not None else store / "payload/runs/index"
    index = ("逐格正式索引 CSV", (index_dir / "source-method-progress.csv").relative_to(store).as_posix())
    md = ["# " + title, "", updated, "", summary, "", EXECUTION_UNIT]
    page = [f"<!doctype html><html lang='zh-CN'><meta charset='utf-8'>",
            f"<meta http-equiv='refresh' content='{interval}'>",
            "<meta name='viewport' content='width=device-width, initial-scale=1'>",
            f"<title>{title}</title>",
            "<style>body{font:15px/1.6 system-ui,sans-serif;color:#192439;background:#f4f6fa;"
            "max-width:1080px;margin:36px auto;padding:0 20px}h1{font-size:30px;line-height:1.2}"
            "h2{font-size:19px;margin-top:32px}.table{overflow:auto;border:1px solid #dce3ec;border-radius:8px}"
            "table{width:100%;border-collapse:collapse;background:white;text-align:left}"
            "th,td{padding:9px 12px;border-bottom:1px solid #e7ebf1;white-space:nowrap}"
            "th{background:#e7edf6}tr:last-child td{border-bottom:0}"
            "a{color:#195493}small{color:#4b586b}</style>",
            f"<h1>{title}</h1><small>{escape(updated)}</small><p>{escape(summary)}</p>",
            f"<p><small>{escape(EXECUTION_UNIT)}</small></p>"]
    for label, headers, rows in tables:
        md.extend(("", "## " + label, "", *markdown_table(headers, rows)))
        page.append(f"<h2>{escape(label)}</h2><div class='table'><table><thead><tr>"
                    + "".join(f"<th scope='col'>{escape(cell)}</th>" for cell in headers)
                    + "</tr></thead><tbody>")
        page.extend("<tr>" + "".join(f"<td>{html_cell(cell)}</td>" for cell in row) + "</tr>" for row in rows)
        page.append("</tbody></table></div>")
    md.extend(("", markdown_cell(index)))
    page.append(f"<p>{html_cell(index)}</p></html>")
    atomic_text(store / f"{REPORT}.md", "\n".join(md) + "\n")
    atomic_text(store / f"{REPORT}.html", "\n".join(page) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="write a single progress snapshot")
    args = parser.parse_args()
    plan = Plan(STORE / "payload")
    jobs = {job.name: job for job in a4_jobs(plan.payload)}
    results = ResultsReadme(plan, jobs.values())
    with lock_file(LOCK) as owner:
        if owner is None:
            raise SystemExit("A live progress writer already has the lock")
        while True:
            now = datetime.now(SHANGHAI)
            try:
                index = latest_result_index(plan.payload)
                summary, tables = snapshot(plan, jobs, now, index)
                render(plan.payload.parent, summary, tables, now, INTERVAL, index)
                active = next(rows for label, _, rows in tables if label == "当前任务")
                atomic_text(plan.payload.parent / README, results.render(summary, active, now, INTERVAL, index))
            except (OSError, ValueError, TypeError, KeyError, StopIteration) as error:
                if args.once:
                    raise
                print(f"{now.isoformat()} snapshot failed: {error}", file=sys.stderr, flush=True)
            if args.once:
                return
            sleep(INTERVAL)


if __name__ == "__main__":
    main()
