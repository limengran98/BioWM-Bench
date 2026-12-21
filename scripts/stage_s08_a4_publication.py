"""Stage verified S08 A4 results using the repository's publication layout."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from biowm.bergen_benchmark import write_json
from biowm.s02_benchmark import digest
from scripts.run_s08_a4 import RUN


PAGE = Path("docs/s08-a4-origin-frame.md")
BUNDLE = Path("docs/benchmark-index/s08-a4-origin-frame")
HEADER = "| 方法 | 隐藏 nMAE | 揭示 nMAE | 揭示后配对差均值 | 配对差样本标准差 | 揭示后胜出采集日 |"


def render(template, report):
    methods = report["requested_methods"]
    verified = report["verified_methods"]
    intro, divider, _ = template.partition("\n" + HEADER)
    if not divider:
        raise ValueError("S08 A4 publication template is missing its results table")
    table = [HEADER, "| --- | ---: | ---: | ---: | ---: | ---: |"]
    improved = 0
    below_model_on_both_folds = 0
    first = verified[methods[0]]
    acquisitions = len(first["acquisitions"])
    for method in methods:
        result = verified[method]
        statistics = result["fold_statistics"]
        scores = statistics["model_nmae"]
        difference = statistics["persistence_minus_model_nmae"]["updated"]
        mean_difference = f"{difference['mean']:.6f}".replace("-", "−")
        wins = result["acquisitions_with_lower_model_nmae"]["updated"]
        table.append(f"| {method} | {scores['frozen']['mean']:.6f} | {scores['updated']['mean']:.6f} | "
                     f"{mean_difference} | {difference['sample_sd']:.6f} | {wins}/{acquisitions} |")
        folds = result["folds"].values()
        improved += all(fold["model_nmae"]["updated"] < fold["model_nmae"]["frozen"] for fold in folds)
        below_model_on_both_folds += all(fold["persistence_minus_model_nmae"]["updated"] < 0 for fold in folds)
    persistence = first["fold_statistics"]["persistence_nmae"]
    table.append(f"| 匹配持久性 | {persistence['frozen']['mean']:.6f} | {persistence['updated']['mean']:.6f} | — | — | — |")
    notes = (f"揭示起点帧后，{improved}/{len(methods)} 种模型的两折误差均下降。"
             f"持久性参照在两折均低于 {below_model_on_both_folds}/{len(methods)} 种模型。"
             f"全部 {len(methods)} 种方法的两折 H100 首评与独立复评逐折一致。")
    if "B08" in methods:
        notes += "B08 两个视图共用同批次的 Torch 与 NumPy 随机种子。"
    notes += ("队列审计保留建队时的收据清单，完整的复评证据随候选结果发布。"
              "[配对统计、逐日数据与样本方差](benchmark-index/s08-a4-origin-frame/paired-summary.json) · "
              "[完整核验收据](benchmark-index/s08-a4-origin-frame/verification.json)")
    reproducibility = ("评分和汇总入口见 [运行脚本](../scripts/run_s08_a4.py) · "
                       "[复核脚本](../scripts/summarize_s08_a4.py)。")
    return intro + "\n" + "\n".join(table) + "\n\n" + notes + "\n\n" + reproducibility + "\n"


def stage_publication(payload, audit, report, template, output):
    methods = report["requested_methods"]
    if report["awaiting_independent_replay"] or not methods or set(report["verified_methods"]) != set(methods):
        raise ValueError("S08 A4 publication requires all requested methods to be independently verified")
    cohort = audit.read_bytes()
    if sha256(cohort).hexdigest() != report["cohort_audit_sha256"]:
        raise ValueError("S08 A4 cohort audit has changed after verification")
    source = payload / "pilot-runs/S08" / RUN
    proofs = {}
    for method in methods:
        folder = source / method
        record = report["verified_methods"][method]["evidence"]
        paths = {"run_spec": (folder / "run-spec.json", record["run_spec_sha256"]),
                 "verification": (folder / "verification.json", record["verification_sha256"]),
                 "runtime_lock": (folder / "primary/runtime-lock.json", record["runtime_lock_sha256"]["primary"])}
        proofs[method] = {}
        for key, (path, expected) in paths.items():
            content = path.read_bytes()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"S08 A4 {method} {key} has changed after verification")
            proofs[method][key] = json.loads(content)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".s08-a4-publication-", dir=output.parent) as path:
        root = Path(path) / "staged"
        bundle = root / BUNDLE
        bundle.mkdir(parents=True)
        (root / PAGE).write_text(render(template.read_text(encoding="utf-8"), report), encoding="utf-8")
        (bundle / "cohort-audit.json").write_bytes(cohort)
        write_json(bundle / "paired-summary.json", report)
        write_json(bundle / "verification.json", {key: report[key] for key in ("source", "task", "variant")} |
                   {"methods": proofs})
        files = [PAGE, *(BUNDLE / name for name in ("cohort-audit.json", "paired-summary.json", "verification.json"))]
        write_json(root / "manifest.json", {"methods": methods,
                                            "files": {str(name): digest(root / name) for name in files}})
        if output.exists():
            if any(digest(output / name) != digest(root / name) for name in (*files, Path("manifest.json"))):
                raise ValueError(f"S08 A4 publication stage differs at {output}")
            return
        root.rename(output)
