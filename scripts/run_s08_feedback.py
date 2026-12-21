"""Freeze and run the S08 acquisition-level feedback candidate on H100."""

import argparse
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
from biowm.interfaces import SplitMember, validate_splits
from biowm.metrics import budget_auc
from biowm.prefix_models import runtime_lock
from biowm.registry import Registry
from biowm.s02_benchmark import digest
from biowm.s08_benchmark import ARCHIVE
from scripts.run_acp_h100 import lock_file
from scripts import run_s08_background_transfer as background


RUN = "c-two-acquisition-feedback-h100-v1"
VARIANT = "same_stimulus_ordered_acquisition_feedback"
ROUNDS = (0, 1, 2)


def prepare(payload, root):
    parent = root.parent / background.RUN
    source_plan = parent / "run-spec.json"
    transfer = read_document(source_plan)
    verified = read_document(parent / "verification.json")
    if (verified["status"], verified["source"], verified["task"], verified["method"]) != (
            "h100_candidate_replays_verified", "S08", "B", "B01") or verified["run_spec_sha256"] != digest(source_plan):
        raise ValueError("S08 feedback requires the verified archive well assignments")
    original = transfer["splits"]
    initial, old = sorted(original["train"])
    feedback = sorted(original["support"] + original["validation"])
    query = sorted(original["query"])
    if len(feedback) != 2 or len(query) != 2 or not initial < old < feedback[0] < feedback[1] < query[0] < query[1]:
        raise ValueError("S08 feedback acquisitions must precede the fixed new query dates")
    splits = {"train": [initial], "old_query": [old], "feedback": feedback, "query": query}
    wells = transfer["wells"]
    if set(wells) != {day for days in splits.values() for day in days}:
        raise ValueError("The candidate does not assign every S08 acquisition")
    validate_splits((SplitMember(member, role, {"acquisition": day, "well": member})
                     for role, days in splits.items() for day in days for member in wells[day]), ("acquisition", "well"))
    if set(wells[initial].values()) != set(wells[old].values()):
        raise ValueError("S08 old-task query must use the same treatment conditions as source fit")
    write_json(root / "run-spec.json", {
        "source": "S08", "task": "C", "method": "B01", "variant": VARIANT, "status": "candidate_split_frozen",
        "archive_sha256": transfer["archive_sha256"], "source_well_plan_sha256": digest(source_plan),
        "splits": splits, "wells": wells, "rounds": list(ROUNDS), "forecast": transfer["forecast"],
        "fit": "The fixed source normalization, followed by ridge refits with cumulative past feedback acquisitions.",
        "scope": "Feedback and query acquisitions share the one recorded stimulus schedule.",
        "aggregation": "Windows within track, tracks within well, wells within condition, conditions within day, then days within evaluation set.",
    }, freeze=True)


def evaluate(archive, days, wells, models, center, scale, device):
    results = {}
    for day in days:
        print(f"S08 Task C scoring {day} on H100", flush=True)
        by_well = {}
        for member, condition in sorted(wells[day].items()):
            recording = background.load_well(archive, member, device)
            parts = [prefix.score_movie(model, [recording], center, scale) for model in models]
            counts = {key: parts[0][key] for key in ("scored_rois", "windows", "windows_without_truth")}
            if any(part[key] != value for part in parts for key, value in counts.items()) or len(
                    {part["nmae"]["persistence"] for part in parts}) != 1:
                raise ValueError(f"S08 feedback changed query inputs in {member}")
            by_well[member] = {"condition": condition, "counts": counts,
                               "nmae": {str(i): {key: part["nmae"][key] for key in background.SCORES}
                                        for i, part in zip(ROUNDS, parts, strict=True)}}
        results[day] = by_well
    return results


def curve(days):
    by_day = {}
    for day, wells in days.items():
        conditions = {row["condition"] for row in wells.values()}
        by_day[day] = {
            str(i): {key: mean(mean(row["nmae"][str(i)][key] for row in wells.values() if row["condition"] == condition)
                               for condition in sorted(conditions)) for key in background.SCORES}
            for i in ROUNDS
        }
    scores = {str(i): {key: mean(row[str(i)][key] for row in by_day.values()) for key in background.SCORES}
              for i in ROUNDS}
    return {"by_day": by_day, "nmae": scores,
            "budget_auc": {key: budget_auc([(i, scores[str(i)][key]) for i in ROUNDS], max_budget=ROUNDS[-1])
                           for key in background.SCORES}}


def run_lane(payload, plan):
    device, runtime = runtime_lock("B01", "cuda")
    torch.manual_seed(SEED)
    registry = Registry.load()
    source, = checked_files(payload / "data/manifests/S08.json", "S08", (ARCHIVE,))
    if source.sha256 != plan["archive_sha256"]:
        raise ValueError("S08 feedback source archive changed")
    split, wells = plan["splits"], plan["wells"]
    with ZipFile(source.local_path) as archive:
        print("S08 Task C loading initial acquisition on H100", flush=True)
        examples = [background.load_well(archive, member, device) for member in sorted(wells[split["train"][0]])]
        center, scale = prefix.normalize(examples)
        fits = [prefix.fit(registry, examples, center, scale, device)]
        for day in split["feedback"]:
            print(f"S08 Task C refitting with feedback {day} on H100", flush=True)
            examples.extend(background.load_well(archive, member, device) for member in sorted(wells[day]))
            fits.append(prefix.fit(registry, examples, center, scale, device))
        del examples
        models = [model for model, _ in fits]
        evaluations = {role: evaluate(archive, split[role], wells, models, center, scale, device)
                       for role in ("query", "old_query")}
    summaries = {role: curve(days) for role, days in evaluations.items()}
    return {
        "runtime": runtime, "source_center": float(center), "source_scale": float(scale),
        "fit": {str(i): {"training_windows": count, "coefficient": model.readout.weight.detach().tolist(),
                         "intercept": model.readout.bias.detach().tolist()}
                for i, (model, count) in zip(ROUNDS, fits, strict=True)},
        "evaluations": evaluations, "summaries": summaries,
        "old_task_error_change": {str(i): summaries["old_query"]["nmae"][str(i)]["B01"]
                                  - summaries["old_query"]["nmae"]["0"]["B01"] for i in ROUNDS},
    }


def run(payload, root, phase):
    with lock_file(root / ".lock") as owner:
        if owner is None:
            raise RuntimeError("The S08 feedback candidate is already running")
        if phase == "prepare":
            prepare(payload, root)
            return
        path = root / "run-spec.json"
        plan = read_document(path)
        if (plan["source"], plan["task"], plan["variant"], plan["method"], plan["rounds"]) != (
                "S08", "C", VARIANT, "B01", list(ROUNDS)):
            raise ValueError("Invalid frozen S08 feedback candidate")
        parent = read_document(root.parent / background.RUN / "primary.json")
        modules = Path(prefix.__file__).parent
        code = {name: digest(modules / name) for name in parent["code_sha256"] if not name.startswith("run_")}
        code.update({Path(module).name: digest(Path(module)) for module in (__file__, background.__file__)})
        binding = {"run_spec_sha256": digest(path), "code_sha256": code}
        if phase in background.LANES:
            result = root / f"{phase}.json"
            if not result.exists():
                write_json(result, {**binding, **run_lane(payload, plan)}, freeze=True)
            elif any(read_document(result)[key] != value for key, value in binding.items()):
                raise ValueError(f"Existing S08 C {phase} does not match the frozen run")
            return
        first, replay = (read_document(root / f"{lane}.json") for lane in background.LANES)
        if first != replay or any(first[key] != value for key, value in binding.items()) or (
                first["runtime"]["device"] != "cuda" or "H100" not in first["runtime"]["cuda"]["device_name"]):
            raise ValueError("S08 C outputs do not match the independent H100 replay")
        write_json(root / "verification.json", {"status": "h100_candidate_replays_verified",
                   "source": "S08", "task": "C", "variant": VARIANT, "method": "B01",
                   "lane_sha256": {lane: digest(root / f"{lane}.json") for lane in background.LANES}, **binding}, freeze=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", *background.LANES, "verify", "all"), default="all")
    args = parser.parse_args()
    payload = args.payload.resolve()
    root = payload / "pilot-runs/S08" / RUN
    if args.phase != "all":
        run(payload, root, args.phase)
        return
    with lock_file(root / ".queue.lock") as owner:
        if owner is None:
            raise RuntimeError("The S08 feedback candidate is already queued")
        for phase in (*background.LANES, "verify"):
            print(f"S08 Task C {phase}", flush=True)
            subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.run_s08_feedback",
                            "--payload", str(payload), "--phase", phase], check=True)


if __name__ == "__main__":
    main()
