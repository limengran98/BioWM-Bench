"""Inspect BioWM-Bench catalogs and run frozen external benchmarks."""

import argparse
import csv
import json
import sys
from pathlib import Path
from zipfile import BadZipFile

from .catalog import PAPER_TASKS, coverage, method_coverage, reference_results
from .registry import DEFAULT_CONFIG_DIR, Registry


def task_arguments(parser, letters):
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--task", choices=[PAPER_TASKS[letter][0] for letter in letters],
                       help="original task key in the score archive")
    tasks.add_argument("--paper-task", choices=list(letters),
                       help="task letter in the manuscript")


def benchmark_commands(parser):
    commands = parser.add_subparsers(dest="benchmark_command", required=True)
    support = commands.add_parser("support", help="show which tasks and sources accept new predictions")
    support.add_argument("--json", action="store_true", help="print the machine-readable support matrix")
    summary = commands.add_parser("summary", help="show coverage of the eight evaluated tasks")
    commands.add_parser("methods", help="list evaluated methods, task letters, sources and setting counts")
    reference = commands.add_parser("reference", help="query the 406 benchmark settings")
    for query in (summary, reference):
        versions = query.add_mutually_exclusive_group()
        versions.add_argument("--archive-v1", action="store_true", help="use the original 238 settings and their historical primary series")
        versions.add_argument("--archive-v2", action="store_true", help="use the 350 settings from release 0.5.0")
    task_arguments(reference, PAPER_TASKS)
    reference.add_argument("--source", help="source ID, for example S04 or O09")
    reference.add_argument("--method", help="method ID or name, for example B03, GRU or Devo")
    reference.add_argument("--groups", action="store_true", help="include paired scores for both references in the current release")
    prepare = commands.add_parser("prepare", help="build a frozen bundle from its pinned source archive")
    prepare.add_argument("--source", default="S04", help="see benchmark support for available sources")
    task_arguments(prepare, PAPER_TASKS)
    archive = prepare.add_mutually_exclusive_group(required=True)
    archive.add_argument("--included", action="store_true", help="use a panel installed with the package")
    archive.add_argument("--archive", type=Path, help="path to the published archive")
    archive.add_argument("--download", action="store_true", help="fetch the pinned archive")
    prepare.add_argument("--output", type=Path, required=True, help="new bundle directory")

    for name, help_text in (("baseline", "write task-specific reference predictions"), ("score", "score a prediction directory")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--bundle", type=Path, required=True)
        task_arguments(command, PAPER_TASKS)
        command.add_argument("--output", type=Path, required=name == "baseline")
        if name == "score":
            command.add_argument("--predictions", type=Path, required=True)
            command.add_argument("--model", required=True, help="model name and revision for the score record")
            command.add_argument("--track", choices=("controlled", "open_pretrained"), required=True)
            command.add_argument("--external-data", help="external weights and data versions for open_pretrained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="validate local catalogs only")
    commands.add_parser("summary", help="show the planning registry and readiness, including unevaluated sources")
    commands.add_parser("storage", help="show audited byte counts and storage totals")
    show = commands.add_parser("show", help="show one source, method or task")
    show.add_argument("id")
    matrix = commands.add_parser("matrix", help="export source × task × method compatibility")
    matrix.add_argument("--source")
    matrix.add_argument("--task")
    benchmark_commands(commands.add_parser("benchmark", help="prepare data and score external predictions"))
    args = parser.parse_args()

    try:
        if args.command == "benchmark":
            if args.benchmark_command == "summary":
                print(coverage(archive_v1=args.archive_v1, archive_v2=args.archive_v2))
                return
            if args.benchmark_command == "methods":
                print(json.dumps(method_coverage(), ensure_ascii=False, indent=2))
                return
            if getattr(args, "paper_task", None):
                args.task = PAPER_TASKS[args.paper_task][0]
            if args.benchmark_command == "reference":
                data = reference_results(task=args.task, source=args.source, method=args.method,
                                         archive_v1=args.archive_v1, archive_v2=args.archive_v2,
                                         groups=args.groups)
                print(json.dumps(data, ensure_ascii=False, indent=2))
                return
            from .external_benchmark import run_command

            run_command(args)
            return
        registry = Registry.load(args.config_dir)
        registry.validate()
        if args.command == "validate":
            print(f"OK {registry.protocol['version']}: {len(registry.by_source)} sources, "
                  f"{len(registry.by_method)} main methods, {len(registry.protocol['tasks'])} task cards")
        elif args.command == "summary":
            print(json.dumps(registry.summary(), ensure_ascii=False, indent=2))
        elif args.command == "storage":
            print(json.dumps(registry.storage_summary(), ensure_ascii=False, indent=2))
        elif args.command == "show":
            entries = {**registry.by_source, **registry.predictors, **registry.protocol["tasks"]}
            if args.id not in entries:
                # Methods added after the original planning exercise have scores
                # but no entry in its historical training/runtime matrix.
                entries.update(method_coverage())
            entry = entries[args.id]
            if registry.method_runtimes and args.id in registry.by_method:
                spec = registry.method_runtimes["methods"][args.id]
                profile = registry.method_runtimes["profiles"][spec["profile"]]
                entry = {**entry, "runtime": {**spec, "environment": profile}}
            print(json.dumps(entry, ensure_ascii=False, indent=2))
        elif args.command == "matrix":
            if args.task and args.task not in registry.protocol["tasks"]:
                raise KeyError(args.task)
            writer = csv.DictWriter(sys.stdout, fieldnames=[
                "source_id", "task", "target", "method_id", "scope", "source_status", "method_status"
            ])
            writer.writeheader()
            writer.writerows(registry.matrix(source_id=args.source, task=args.task))
    except (OSError, KeyError, ValueError, EOFError, BadZipFile) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
