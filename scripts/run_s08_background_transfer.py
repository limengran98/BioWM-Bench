"""Run the frozen S08 B01 background transfer candidate in independent H100 lanes."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
import subprocess
import sys
from zipfile import ZipFile

import torch

from biowm import s13_strain_prefix as prefix
from biowm.bergen_benchmark import SEED, write_json
from biowm.evidence import read_document
from biowm.grouped_prefix import checked_files
from biowm.prefix_models import runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s08_benchmark import ARCHIVE, read_well
from scripts.run_acp_h100 import lock_file


RUN = "b-ste1-to-beas2b-observed-prefix-h100-v1"
VARIANT = "ste1_to_beas2b_same_stimulus_prefix"
LANES = ("primary", "replay")
SCORES = ("B01", "persistence")
BUDGETS = ("0", "1")


def load_well(archive, member, device):
    ids, values, _ = read_well(archive, member)
    return ids, torch.as_tensor(values[..., 0], device=device)


@torch.inference_mode()
def evaluate_well(models, recording, center, scale):
    rows = [prefix.score_movie(model, [recording], center, scale) for model in models]
    counts = {key: rows[0][key] for key in ("scored_rois", "windows", "windows_without_truth")}
    if any(row[key] != value for key, value in counts.items() for row in rows):
        raise ValueError("S08 support budgets scored different windows")
    if rows[0]["nmae"]["persistence"] != rows[1]["nmae"]["persistence"]:
        raise ValueError("S08 persistence predictions changed with the support budget")
    return {"counts": counts, "nmae": {budget: {key: row["nmae"][key] for key in SCORES}
                                      for budget, row in zip(BUDGETS, rows, strict=True)}}


def evaluate_days(archive, partitions, wells, models, center, scale, device):
    results = {}
    for group in partitions:
        print(f"S08 Task B scoring {group} on H100", flush=True)
        by_condition = defaultdict(list)
        day_results = {}
        for member, condition in sorted(wells[group].items()):
            day_results[member] = evaluate_well(models, load_well(archive, member, device), center, scale)
            by_condition[condition].append(day_results[member])
        conditions = {condition: {budget: {key: mean(row["nmae"][budget][key] for row in rows)
                                           for key in SCORES} for budget in BUDGETS}
                      for condition, rows in by_condition.items()}
        results[group] = {"wells": day_results, "condition_nmae": conditions}
    return results


def query_summary(days, strata):
    summary = {}
    for stratum, conditions in strata.items():
        scores = {budget: {key: mean(mean(day["condition_nmae"][condition][budget][key] for condition in conditions)
                                    for day in days.values()) for key in SCORES} for budget in BUDGETS}
        summary[stratum] = {"nmae": scores, "budget_auc": {key: mean(scores[budget][key] for budget in BUDGETS)
                                                          for key in SCORES}}
    return summary


def lane_run(payload, plan):
    device, runtime = runtime_lock("B01", "cuda")
    torch.manual_seed(SEED)
    registry = Registry.load()
    source, = checked_files(payload / "data/manifests/S08.json", "S08", (ARCHIVE,))
    if source.sha256 != plan["archive_sha256"]:
        raise ValueError("The S08 B archive differs from the frozen task")
    split, wells = plan["splits"], plan["wells"]
    with ZipFile(source.local_path) as archive:
        print("S08 Task B loading source and support wells for B01 on H100", flush=True)
        training = [load_well(archive, well, device) for day in split["train"] for well in sorted(wells[day])]
        support = [load_well(archive, well, device) for day in split["support"] for well in sorted(wells[day])]
        center, scale = prefix.normalize(training)
        fits = [prefix.fit(registry, examples, center, scale, device) for examples in (training, training + support)]
        del training, support
        models = [model for model, _ in fits]
        validation = evaluate_days(archive, split["validation"], wells, models, center, scale, device)
        query = evaluate_days(archive, split["query"], wells, models, center, scale, device)
    parameters = {
        budget: {"coefficient": model.readout.weight.detach().tolist(), "intercept": model.readout.bias.detach().tolist(),
                 "training_windows": count}
        for budget, (model, count) in zip(BUDGETS, fits, strict=True)
    }
    return {"runtime": runtime, "source_center": float(center), "source_scale": float(scale), "fit": parameters,
            "validation": validation, "query": query, "query_strata": query_summary(query, plan["query_condition_strata"])}


def run(payload, phase):
    root = payload / "pilot-runs/S08" / RUN
    plan_path = root / "run-spec.json"
    plan = read_document(plan_path)
    identity = (plan["source"], plan["task"], plan["variant"], plan["method"], plan["support_budgets_in_acquisitions"])
    if identity != ("S08", "B", VARIANT, "B01", [0, 1]) or plan["status"] != "candidate_split_frozen":
        raise ValueError("S08 Task B requires the frozen candidate split")
    modules = Path(prefix.__file__).parent
    files = [Path(__file__), *(modules / name for name in ("s13_strain_prefix.py", "prefix_forecast.py", "prefix_models.py",
                                                          "s08_benchmark.py", "trajectory_models.py", "bergen_benchmark.py"))]
    binding = {"run_spec_sha256": digest(plan_path), "code_sha256": {file.name: digest(file) for file in files}}
    with lock_file(root / ".lock") as owner:
        if owner is None:
            raise RuntimeError("The S08 B candidate is already running")
        if phase != "verify":
            lane = root / f"{phase}.json"
            if not lane.exists():
                write_json(lane, {**binding, **lane_run(payload, plan)}, freeze=True)
            elif any(read_document(lane)[key] != value for key, value in binding.items()):
                raise ValueError(f"S08 B {phase} evidence does not match the locked code and split")
            return
        first, replay = (read_document(root / f"{lane}.json") for lane in LANES)
        if (first != replay or any(first[key] != value for key, value in binding.items())
                or first["runtime"]["device"] != "cuda" or "H100" not in first["runtime"]["cuda"]["device_name"]):
            raise ValueError("S08 B H100 runs did not independently reproduce")
        write_json(root / "verification.json", {"status": "h100_candidate_replays_verified",
                   "source": "S08", "task": "B", "variant": VARIANT, "method": "B01",
                   "lane_sha256": {lane: digest(root / f"{lane}.json") for lane in LANES}, **binding}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--phase", choices=(*LANES, "verify", "all"), default="all")
    args = parser.parse_args()
    payload = args.payload.resolve()
    if args.phase != "all":
        run(payload, args.phase)
        return
    with lock_file(payload / "pilot-runs/S08" / RUN / ".queue.lock") as owner:
        if owner is None:
            raise RuntimeError("The S08 B candidate is already queued")
        for phase in (*LANES, "verify"):
            print(f"S08 Task B {phase}", flush=True)
            subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.run_s08_background_transfer",
                            "--payload", str(payload), "--phase", phase], check=True)


if __name__ == "__main__":
    main()
