"""Resume H100 benchmark runs with their frozen runners and staged checkpoints."""

import argparse
from contextlib import contextmanager, nullcontext
import fcntl
from hashlib import sha256
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

from biowm.acp_coordination import active_allocation, cci_fold_active
from biowm.bergen_benchmark import write_json
from biowm.evidence import equal_checkpoint, read_document, same_json


def report_training_progress(runner, source, method, staged_output=None, *, replay=False):
    from torch.optim.optimizer import register_optimizer_step_post_hook

    from scripts import acp_scoring_checkpoint

    train_windows = runner.train_windows

    def train(model, window, labels, *, seed, batch_size):
        fold = seed - runner.SEED
        checkpoint = None
        training_checkpoint = None
        if staged_output is not None:
            checkpoint = staged_output / f".{method}.fold-{fold}.fitted.pt"
            if method == "B07":
                training_checkpoint = staged_output / f".{method}.fold-{fold}.training.pt"
            provenance = acp_scoring_checkpoint.binding(staged_output, source, method, fold, seed, batch_size, len(labels))
            if acp_scoring_checkpoint.restore(checkpoint, provenance, model, labels.device):
                if training_checkpoint is not None:
                    training_checkpoint.unlink(missing_ok=True)
                print(f"{source} {method} fold {fold} resuming held-out scoring from saved fit", flush=True)
                return
        if training_checkpoint is not None:
            import torch

            from biowm import s09_b07_checkpoint

            if labels.device.type != "cuda":
                raise ValueError("Staged B07 training checkpoints require CUDA")
            recipe = {**provenance, "phase": "replay" if replay else "primary",
                      "checkpoint_engine_sha256": sha256(Path(s09_b07_checkpoint.__file__).read_bytes()).hexdigest()}

            def report_b07(message, *, flush=False):
                if message.startswith(f"S09 B07 fold {fold} resuming after "):
                    saved = torch.load(training_checkpoint, map_location="cpu", weights_only=True)
                    print(f"{source} B07 fold {fold} checkpoint restored: "
                          f"{saved['training_seconds']:.0f} prior optimizer seconds", flush=True)
                print(message.replace("S09 B07 fold ", f"{source} B07 fold ", 1), flush=flush)

            with patch.object(s09_b07_checkpoint, "print", report_b07, create=True):
                s09_b07_checkpoint.fit_b07(model, window, labels, fold, seed, training_checkpoint, recipe,
                                           batch_size=batch_size, interval=600)
            acp_scoring_checkpoint.save(checkpoint, provenance, model, labels.device)
            training_checkpoint.unlink()
            print(f"{source} {method} fold {fold} fitted state saved before held-out scoring", flush=True)
            return

        batches = runner.EPOCHS * ((len(labels) + batch_size - 1) // batch_size)
        started = monotonic()
        next_report = started + 600
        updates = 0

        def report(status, elapsed):
            print(f"{source} {method} fold {fold} {status}: {updates:,} optimizer updates, "
                  f"{batches:,} planned batches, {elapsed:.0f} training seconds", flush=True)

        def after_step(_optimizer, _args, _kwargs):
            nonlocal updates, next_report
            updates += 1
            now = monotonic()
            if now >= next_report:
                report("training", now - started)
                next_report = now + 600

        hook = register_optimizer_step_post_hook(after_step)
        try:
            result = train_windows(model, window, labels, seed=seed, batch_size=batch_size)
        finally:
            hook.remove()
        elapsed = monotonic() - started
        if checkpoint is not None:
            acp_scoring_checkpoint.save(checkpoint, provenance, model, labels.device)
        report("training finished", elapsed)
        if checkpoint is not None:
            print(f"{source} {method} fold {fold} fitted state saved before held-out scoring", flush=True)
        return result

    return train


@contextmanager
def staged_prefix_runtime(payload, source, stem, method, stage):
    if stage is None or source == "S02":
        yield False
        return
    from scripts.run_acp_h100 import PROJECT, frozen_source_file

    primary = payload / "runs" / source / f"{stem}-{method}-h100-v1"
    replay = primary.with_name(primary.name + "-replay")
    candidates = [primary / "run-spec.json", replay / "run-spec.json", *sorted(stage.parent.glob("fold-*/run-spec.json"))]
    signatures = set()
    for path in candidates:
        if not path.is_file():
            continue
        recipe = read_document(path)
        digest = recipe.get("source_code_sha256", {}).get("grouped_prefix.py")
        if digest and recipe["source"] == source and recipe["methods"] == [method]:
            signatures.add(digest)
    if len(signatures) > 1:
        raise ValueError(f"ACP stages disagree on the frozen grouped prefix source for {source} {method}")
    if not signatures:
        yield False
        return
    historical = frozen_source_file("grouped_prefix.py", signatures.pop(), payload.parent)
    if historical == PROJECT / "biowm/grouped_prefix.py":
        yield False
        return
    import biowm

    if any(name in sys.modules for name in ("biowm.grouped_prefix", "biowm.prefix_models")):
        raise RuntimeError("Select the frozen grouped prefix source before importing the fold runner")
    with TemporaryDirectory(prefix="biowm-acp-source-") as scratch:
        overlay = Path(scratch)
        for file in (PROJECT / "biowm").glob("*.py"):
            (overlay / file.name).symlink_to(historical if file.name == historical.name else file)
        with patch.object(biowm, "__path__", [str(overlay), *biowm.__path__]):
            yield True


@contextmanager
def staged_a1_adapter(payload, source, primary, runner, stage):
    spec = primary / "run-spec.json"
    if stage is None or source == "S02" or not spec.is_file():
        yield
        return
    registry = runner.Registry.load()
    adapter = registry.by_source[source]["adapter"]
    module = adapter["tasks"]["A1"].get("benchmark_module")
    if not module or adapter["entrypoint"] == f"{module}:adapter":
        yield
        return
    fingerprints = read_document(spec)["source_code_sha256"]
    filename = module.rsplit(".", 1)[-1] + ".py"
    if filename not in fingerprints:
        yield
        return
    from scripts.run_acp_h100 import frozen_source_file

    frozen_source_file(filename, fingerprints[filename], payload.parent)
    adapter["entrypoint"] = f"{module}:adapter"
    with patch.object(runner.Registry, "load", return_value=registry):
        yield


def resume_prefix(payload, source, stem, method, replay, *, fold=None, stage=None):
    with staged_prefix_runtime(payload, source, stem, method, stage) as historical:
        _resume_prefix(payload, source, stem, method, replay, fold, stage, historical)


def _resume_prefix(payload, source, stem, method, replay, fold, stage, historical):
    if stage is None and active_allocation(payload.parent):
        print("ACP owns the four-H100 queue; deferring this legacy worker", flush=True)
        raise SystemExit(75)

    import torch

    if source == "S02":
        from biowm import s02_models as runner

        score_key = "within_replicate_macro_nmae"
    else:
        from biowm import prefix_models as runner

        score_key = "fold_nmae"

    runs = payload / "runs" / source
    baseline = runs / f"{stem}-v1"
    primary = runs / f"{stem}-{method}-h100-v1"
    canonical = primary.with_name(primary.name + "-replay") if replay else primary
    if stage is not None:
        phase = "replay" if replay else "primary"
        name = f"{source}/{method}/{phase}/{fold}"
        waiting = cci_fold_active(payload.parent, name)
        if waiting:
            print(f"Waiting for CCI to finish the same fold: {name}", flush=True)
        while cci_fold_active(payload.parent, name):
            sleep(5)
        if waiting:
            files = [canonical / f"{method}.fold-{fold}{suffix}" for suffix in (".metrics.json", ".pt")]
            if all(file.is_file() and file.stat().st_size for file in files):
                from scripts.run_acp_h100 import Case, Fold, verify_fold

                verify_fold(Fold(Case(source, stem, method), phase, fold, 0), canonical)
                print(f"Already completed by CCI: {name}", flush=True)
                return
    output = stage if stage is not None else canonical
    if stage is not None and stage.is_relative_to(payload / "runs"):
        raise ValueError("Individual folds must stage outside the formal runs directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = read_document(baseline / "run-spec.json")
        if frozen["source"] != source:
            raise ValueError("The selected prefix baseline belongs to another source")
        expected = set(map(int, frozen["splits"])) if source == "S02" else set(range(1, len(frozen["splits"]) + 1))
        if fold is not None:
            if fold not in expected:
                raise ValueError(f"Fold {fold} is absent from the frozen splits")
            expected = {fold}
        completed = {}
        for fold in sorted(expected):
            metrics = output / f"{method}.fold-{fold}.metrics.json"
            weights = output / f"{method}.fold-{fold}.pt"
            if not (metrics.is_file() and weights.is_file()):
                continue
            details = read_document(metrics)
            checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            assignment = f"fold-{fold}.json"
            if (details["fold"] != fold or not isfinite(details[score_key][method])
                    or (checkpoint["method"], checkpoint["fold"]) != (method, fold) or not checkpoint["state_dict"]):
                raise ValueError(f"Invalid preserved prefix fold {fold} in {output}")
            if source != "S02" and not same_json(baseline / assignment, output / assignment):
                raise ValueError(f"Preserved prefix fold {fold} has a different split")
            if replay and (not same_json(primary / metrics.name, metrics)
                           or not equal_checkpoint(primary / weights.name, weights)):
                raise ValueError(f"Preserved replay fold {fold} differs from the primary run")
            completed[str(fold)] = details[score_key]

        def pending_folds(values, start=0):
            return ((index, value) for index, value in enumerate(values, start)
                    if index in expected and str(index) not in completed)

        def write_run(path, document, *, freeze=False):
            if path == output / "summary.json":
                document = {**document, "folds": {**completed, **document["folds"]}}
                if set(map(int, document["folds"])) != expected:
                    raise ValueError("The prefix summary does not cover every frozen fold")
                if historical:
                    from scripts.run_acp_h100 import Case, Fold, lock_file, promote

                    # The active coordinator may still have the old live-file validator in memory.
                    selected, = expected
                    shard = Fold(Case(source, stem, method), "replay" if replay else "primary", selected, 0)
                    with lock_file(canonical / ".lock", blocking=True):
                        write_json(path, document, freeze=freeze)
                        promote(shard, output, canonical, primary, baseline, store=payload.parent)
                    return
            if source == "S02" and path == output / "run-spec.json":
                document = {**document, "splits": frozen["splits"]}
            write_json(path, document, freeze=freeze)

        print(f"{source} {method} preserving prefix folds {list(completed)}", flush=True)
        manifest = payload / "data" / "manifests" / f"{source}.json"
        scoring = nullcontext()
        if stage is not None:
            from scripts.acp_scoring_progress import report_progress

            selected, = expected
            scoring = patch.object(runner, "predict", report_progress(runner.predict, frozen, method, selected))
        with (
            staged_a1_adapter(payload, source, primary, runner, stage),
            patch.object(runner, "write_json", write_run),
            patch.object(runner, "train_windows", report_training_progress(runner, source, method, stage, replay=replay)),
            scoring,
        ):
            if source == "S02":
                load_frozen = runner.load_frozen

                def pending_splits(*args):
                    spec, fields = load_frozen(*args)
                    splits = {key: value for key, value in spec["splits"].items()
                              if int(key) in expected and key not in completed}
                    return {**spec, "splits": splits}, fields

                with patch.object(runner, "load_frozen", pending_splits):
                    runner.run(baseline, manifest, output, method, 4)
            else:
                with patch.object(runner, "enumerate", pending_folds, create=True):
                    runner.run(baseline, manifest, output, method, "cuda")


def resume(payload, source):
    runs = payload / "runs" / source
    if source == "S02":
        from biowm import s02_models as runner

        method = "B06"
        inputs = runs / "a1-binary-v1"
        primary = runs / "a1-binary-B06-h100-v1"
        fit_spec = "run-spec.json"
        score_key = "within_replicate_macro_nmae"
    else:
        from biowm import o10_cpa as runner

        method = "B11"
        inputs = runs / "b-controlled-donor-v1"
        primary = inputs / "B11-donor-h100"
        fit_spec = "fit-spec.json"
        score_key = "mean_budget_auc"

    replay = primary.with_name(primary.name + "-replay")
    with (replay / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in (fit_spec, "runtime-lock.json"):
            if not same_json(primary / name, replay / name):
                raise ValueError(f"Primary and replay differ in {name}")
        summary = read_document(primary / "summary.json")
        completed = {}
        for fold in summary["folds"]:
            stem = f"{method}.fold-{fold}"
            metrics = replay / f"{stem}.metrics.json"
            weights = replay / f"{stem}.pt"
            if metrics.is_file() and weights.is_file():
                if not same_json(primary / metrics.name, metrics) or not equal_checkpoint(primary / weights.name, weights):
                    raise ValueError(f"Existing replay fold {fold} differs from the primary run")
                completed[fold] = read_document(metrics)[score_key]

        missing = set(summary["folds"]) - completed.keys()
        print(f"{source} {method} verified replay folds {sorted(completed)}; remaining {sorted(missing)}", flush=True)

        def write_replay(path, document, *, freeze=False):
            if path == replay / "summary.json":
                document = {**document, "folds": {**completed, **{str(k): v for k, v in document["folds"].items()}}}
            if source == "S02" and path == replay / fit_spec:
                document = {**document, "splits": read_document(inputs / "run-spec.json")["splits"]}
            write_json(path, document, freeze=freeze)

        if missing:
            with patch.object(runner, "write_json", write_replay):
                if source == "S02":
                    load_frozen = runner.load_frozen

                    def pending_splits(*args):
                        frozen, fields = load_frozen(*args)
                        return {**frozen, "splits": {k: v for k, v in frozen["splits"].items() if k in missing}}, fields

                    with patch.object(runner, "load_frozen", pending_splits):
                        runner.run(inputs, payload / "data" / "manifests" / "S02.json", replay, method, 4)
                else:
                    def pending_donors(path):
                        frozen = read_document(path)
                        if path == inputs / "run-spec.json":
                            return {**frozen, "folds": [row for row in frozen["folds"] if str(row["fold"]) in missing]}
                        return frozen

                    with patch.object(runner, "read_document", pending_donors):
                        runner.run(inputs, replay)
        else:
            write_replay(replay / "summary.json", {**summary, "folds": {}})

        if not same_json(primary / "summary.json", replay / "summary.json"):
            raise ValueError("Reconstructed replay summary differs from the primary run")
        for fold in missing:
            stem = f"{method}.fold-{fold}"
            metrics, weights = f"{stem}.metrics.json", f"{stem}.pt"
            if not same_json(primary / metrics, replay / metrics) or not equal_checkpoint(primary / weights, replay / weights):
                raise ValueError(f"New replay fold {fold} differs from the primary run")
        print(f"{source} {method} all {len(summary['folds'])} replay folds verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--prefix-stem")
    parser.add_argument("--method")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    if (args.fold is None) != (args.stage is None):
        parser.error("--fold and --stage must be supplied together")
    if args.prefix_stem and args.method and args.source != "O10":
        resume_prefix(args.payload.resolve(), args.source, args.prefix_stem, args.method, args.replay,
                      fold=args.fold, stage=args.stage.resolve() if args.stage else None)
    elif args.source in ("S02", "O10") and not (args.prefix_stem or args.method or args.replay or args.stage):
        resume(args.payload.resolve(), args.source)
    else:
        parser.error("supply S02 or O10, or specify the frozen prefix stem and method")
