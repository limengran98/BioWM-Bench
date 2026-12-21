"""Export the report's 238 formal results for the public benchmark CLI."""

from collections import Counter, defaultdict
from csv import DictReader
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs/report-figures"
OUTPUT = ROOT / "biowm/reference_results_v1.json"
TASKS = {
    "单细胞轨迹预测": ("A1", "主结果", 104),
    "群体分布预测": ("A2", "原方案", 24),
    "终点蛋白预测": ("A3", "主结果", 3),
    "新测量与预测更新": ("A4", "看到新读数后", 80),
    "新干预与新背景": ("B", "主结果", 23),
    "固定反馈校正": ("C", "校正后", 2),
    "已测候选顺序": ("D", "读取 16 条", 2),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(filename):
    with (TABLES / filename).open(encoding="utf-8", newline="") as stream:
        return list(DictReader(stream, delimiter="\t"))


def normalize_series(row):
    stats = {"test_groups": int(row["n"]), "control": row["control"]}
    for label, prefix in (("model", "model"), ("control", "reference"), ("paired_advantage", "paired")):
        stats[label + "_mean"] = float(row[prefix + "_mean"])
        sd = row[prefix + "_sd"]
        stats[label + "_sample_sd"] = None if sd == "" else float(sd)
    return stats


def main():
    atlas = defaultdict(dict)
    for row in table("atlas_statistics.tsv"):
        if row["kind"] != "正式结果":
            continue
        entries = atlas[row["id"]]
        if row["series"] in entries:
            raise ValueError(f"Duplicate series for {row['id']}")
        entries[row["series"]] = row

    methods = {m["name"]: m["id"] for m in read_json(ROOT / "configs/methods.json")["methods"]}
    methods.update({"GRU": "B03", "TCN": "B04", "Transformer": "B05", "TxPert": "B14"})
    rows = []
    for i, report in enumerate(table("formal_source_data.tsv"), 1):
        result_id = f"F{i:03}"
        task, primary, _ = TASKS[report["任务"]]
        source = re.search(r"/runs/([SMO]\d{2})/", report["首跑记录"])[1]
        series = atlas.pop(result_id)
        row = series[primary]
        if (row["task"], row["dataset"], row["method"], row["setting"], row["n"]) != (
            report["任务"], report["公开数据来源"], report["方法"], report["评测条件"], report["测试组数"]
        ):
            raise ValueError(f"{result_id} differs between the report and the atlas")
        rows.append({
            "result_id": result_id, "task": task, "source_id": source, "source_name": row["dataset"],
            "method_id": methods[row["method"]], "method": row["method"], "setting": row["setting"],
            "metric": row["metric"], "primary_series": primary,
            "series": {name: normalize_series(r) for name, r in series.items()},
        })

    if atlas or Counter(r["task"] for r in rows) != {task: n for task, _, n in TASKS.values()}:
        raise ValueError("The catalog does not cover all seven reported tasks")
    if len({(r["source_id"], r["method_id"]) for r in rows}) != 142:
        raise ValueError("The catalog does not cover all 142 reported source–method pairs")
    metadata = {"catalog_version": "report-2026-12-06", "formal_results": 238, "source_method_pairs": 142,
                "sources": 23, "methods": 15, "task_counts": {task: n for task, _, n in TASKS.values()}}
    with OUTPUT.open("w", encoding="utf-8") as out:
        out.write('{"metadata": ' + json.dumps(metadata, ensure_ascii=False) + ',\n"results": [\n')
        out.write(",\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows))
        out.write("\n]}\n")


if __name__ == "__main__":
    main()
