"""Build a filterable workbook from the accepted BioWM-Bench index and the H100 queue."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from scripts.benchmark_result_rows import DOCS, ROOT, TASKS, ablation_results, formal_results, pending_results, read_json
from scripts.run_acp_h100 import Plan, STORE
from scripts.run_acp2_h100 import a4_jobs


def source_link(cell, path, output):
    if path is None or not path.exists():
        return
    if path.is_dir() and (path / "summary.json").exists():
        path = path / "summary.json"
    cell.hyperlink = os.path.relpath(path, output.parent)
    cell.font = Font(name="等线", size=10, bold=True, color="126597", underline="single")


def heading(sheet, title, subtitle, headers, widths):
    sheet.sheet_view.showGridLines = False
    end = len(headers)
    for i, (value, size, color, background) in enumerate(
        ((title, 19, "FFFFFF", "173245"), (subtitle, 10, "29485A", "E6F2F1")), 1
    ):
        sheet.merge_cells(start_row=i, start_column=1, end_row=i, end_column=end)
        cell = sheet.cell(i, 1, value)
        cell.font = Font(name="等线", size=size, color=color, bold=i == 1)
        cell.fill = PatternFill("solid", fgColor=background)
        cell.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        sheet.row_dimensions[i].height = 33 if i == 1 else 34
    sheet.append(headers)
    sheet.row_dimensions[3].height = 25
    for idx, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(idx)].width = width
        cell = sheet.cell(3, idx)
        cell.fill = PatternFill("solid", fgColor="235C60")
        cell.font = Font(name="等线", bold=True, color="FFFFFF", size=10)
        cell.alignment = Alignment(vertical="center", wrap_text=True, indent=1)
    sheet.sheet_view.zoomScale = 90


def body(sheet, row, *, group_start=False, height=34):
    sheet.row_dimensions[row].height = height
    for idx, cell in enumerate(sheet[row], 1):
        bg = "F0F6F7" if row % 2 else "FFFFFF"
        cell.fill = PatternFill("solid", fgColor=bg)
        cell.font = Font(name="等线", size=10, color="213544", bold=idx == 1)
        cell.alignment = Alignment(vertical="center", wrap_text=True, indent=1,
                                   horizontal="right" if isinstance(cell.value, (int, float)) else "left")
        if group_start:
            cell.border = Border(top=Side(style="thin", color="8DB1B1"))


def overview(sheet, formal, pending, extra, timestamp):
    heading(sheet, "BioWM-Bench 整体结果",
            f"{timestamp} 北京时间  ·  统计单位为来源 × 任务 × 方法 × 评测版本  ·  详细数值见结果明细",
            ["任务", "评测问题", "已验收规格", "覆盖来源", "队列内待验收", "主要指标", "已验证结果"],
            [10, 26, 13, 12, 16, 30, 83])
    notes = {}
    for task in ("A1", "A2", "A3"):
        rows = [r for r in formal if r.task == task]
        wins = sum(r.difference > 0 for r in rows)
        notes[task] = f"{wins}/{len(rows)} 个规格的折均误差低于表中参照。"
    matched = [r for r in extra if r.reference == "同起点持久性" and r.setting != "同用首个快照"]
    notes["A2"] += f" 同起点核对为 {sum(r.difference > 0 for r in matched)}/{len(matched)}，见补充对照。"
    seen_a4 = [r for r in formal if r.task == "A4"]
    notes["A4"] = (f"揭示后 {sum(r.difference > 0 for r in seen_a4)}/{len(seen_a4)} 个规格的折均 nMAE 低于匹配持久性。"
                   "每个规格另列揭示前误差和模型自身收益。")
    notes["B"] = "同来源、同协议内比较。O03 匹配对照优于全部 7 个模型。Tahoe 全覆盖协议的两个模型误差均高于 DMSO。"
    feedback = {r.method: r for r in formal if r.task == "C"}
    replay = {r.method: r for r in formal if r.task == "D"}
    notes["C"] = (f"CPA 校正后查询 AUC {feedback['B11'].value:.5f}，State {feedback['B13'].value:.5f}，"
                  f"固定 DMSO {feedback['B11'].reference_value:.5f}。")
    notes["D"] = (f"预算 16 时，优先覆盖较随机次序的终轮误差优势为 CPA {replay['B11'].difference:+.5f}，"
                  f"State {replay['B13'].difference:+.5f}。另有发现回放。")
    for task, (title, metric) in TASKS.items():
        related = [r for r in formal if r.task == task]
        sheet.append([task, title, len(related), len({r.source for r in related}),
                      sum(r.task == task for r in pending), metric, notes[task]])
        body(sheet, sheet.max_row, height=38)
    sheet.append(["合计", "来源跨任务去重", len(formal), len({r.source for r in formal}),
                  len(pending), None, f"另有 {len(extra)} 行已核验的消融、同起点与发现回放对照。"])
    body(sheet, sheet.max_row, group_start=True)
    if pending:
        text = "、".join(f"{r.source} {r.task} {r.method}" for r in sorted(
            pending, key=lambda r: (r.task, r.source, r.method)))
        sheet.append(["待出结果", text])
        sheet.merge_cells(start_row=sheet.max_row, start_column=2, end_row=sheet.max_row, end_column=7)
        body(sheet, sheet.max_row, height=26)
    for tab, label in (("结果明细", "筛选全部规格"), ("补充对照", "查看消融及同起点结果")):
        sheet.append([tab, label])
        body(sheet, sheet.max_row, height=24)
        cell = sheet.cell(sheet.max_row, 2)
        cell.hyperlink = f"#'{tab}'!A1"
        cell.style = "Hyperlink"
    for caption, text in (
        ("留空", "已排定但整组未完成的结果单元格保持空白。"),
        ("配对优势", "以每一折计算。低值优指标使用参照−方法，高值优指标使用方法−参照。正值表示方法占优。"),
        ("折间 SD", "样本标准差。只有一折时留空。折间波动仅描述这些留出划分。"),
        ("统计范围", "同一来源可有多个任务、方法或协议。重复来源共享数据，按规格汇总仅用于描述覆盖。"),
    ):
        sheet.append([caption, text])
        sheet.merge_cells(start_row=sheet.max_row, start_column=2, end_row=sheet.max_row, end_column=7)
        body(sheet, sheet.max_row, height=25)
    sheet.freeze_panes = "C4"


def detail(sheet, rows, output, sources, methods, subtitle):
    heading(sheet, sheet.title, subtitle,
            ["任务", "来源", "方法", "评测设置", "指标", "折数", "方法均值", "参照", "参照均值",
             "配对优势", "优势折间 SD", "优势折数", "方法折间 SD", "复跑与进度", "说明", "首跑或数据",
             "独立复跑", "参照证据", "索引版本"],
            [8, 24, 23, 26, 20, 8, 13, 17, 13, 13, 13, 13, 13, 24, 46, 15, 15, 15, 28])
    prior = None
    for row in sorted(rows, key=lambda r: (r.task, r.source, r.setting, r.method)):
        source = row.source + " " + sources[row.source]
        method = row.method + " " + methods[row.method] if row.method in methods else row.method
        sheet.append([row.task, source, method, row.setting, row.metric, row.folds, row.value, row.reference or None,
                      row.reference_value, row.difference, row.difference_sd,
                      f"{row.wins}/{row.folds}" if row.wins is not None else None, row.model_sd, row.status,
                      row.note or None, None, None, None, row.variant or None])
        idx = sheet.max_row
        body(sheet, idx, group_start=(row.task, row.source) != prior, height=35)
        prior = (row.task, row.source)
        for col in (7, 9, 10, 11, 13):
            sheet.cell(idx, col).number_format = "0.000000;[Red]-0.000000;0.000000"
        if row.difference is not None and row.difference != 0:
            sheet.cell(idx, 10).fill = PatternFill(
                "solid", fgColor="D5EEE4" if row.difference > 0 else "F7E7E3")
        if row.value is None:
            sheet.cell(idx, 14).fill = PatternFill("solid", fgColor="FFF0CD")
        for col, label, path in (
            (16, "打开", row.run), (17, "打开", row.replay), (18, "打开", row.ref_evidence)
        ):
            if path is not None and path.exists():
                cell = sheet.cell(idx, col, label)
                source_link(cell, path, output)
    sheet.freeze_panes = "D4"
    sheet.auto_filter.ref = f"A3:S{sheet.max_row}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, default=STORE / "payload")
    parser.add_argument("--output", type=Path, default=DOCS / "BioWM-Bench-整体结果.xlsx")
    args = parser.parse_args()
    payload, output = args.payload.resolve(), args.output.resolve()
    index = payload / "runs/index/data-task-method.csv"
    start_hash = sha256(index.read_bytes()).hexdigest()
    formal = list(formal_results(payload))
    keys = {(r.task, r.source, r.method) for r in formal}
    pending = list(pending_results(Plan(payload), a4_jobs(payload), keys))
    extra = list(ablation_results())
    sources = {item["id"]: item["name"] for item in read_json(ROOT / "configs/datasets.json")["sources"]}
    methods = {item["id"]: item["name"] for item in read_json(ROOT / "configs/methods.json")["methods"]}
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    book = Workbook()
    book.active.title = "结果总览"
    overview(book.active, formal, pending, extra, timestamp)
    detail(book.create_sheet("结果明细"), formal + pending, output, sources, methods,
           "每行是一项评测规格。配对优势为正时方法占优。待验收的整组结果留空。")
    detail(book.create_sheet("补充对照"), extra, output, sources, methods,
           "已独立核验的输入消融、同起点复核、多起点拟合与发现回放。")
    if sha256(index.read_bytes()).hexdigest() != start_hash:
        raise RuntimeError("Run index changed during export. Run the exporter again.")
    temporary = output.with_name(f".{output.stem}.{os.getpid()}.xlsx")
    try:
        book.save(temporary)
        with ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Workbook archive integrity check failed")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Accepted {len(formal)} {dict(Counter(r.task for r in formal))}; queued {len(pending)}; "
          f"supplementary {len(extra)}; {output}")


if __name__ == "__main__":
    main()
