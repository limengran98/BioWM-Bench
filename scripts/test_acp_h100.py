"""Focused tests for the four-H100 coordinator with temporary fold outputs."""

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from biowm import prefix_models, s02_models
from biowm.acp_coordination import active_allocation, remote_allocation
from scripts import run_acp_h100 as queue


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class ACPTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = Path(temporary.name)
        self.payload = self.store / "payload"
        self.runs = self.payload / "runs"
        self.staging = self.store / "acp4-folds"
        self.case = queue.Case("S01", "a1-fixture", "B07")
        self.baseline = self.case.baseline(self.runs)
        self.fixed = {
            "source": self.case.source, "task": "A1", "variant": "fixture",
            "splits": {"1": {"a": "train", "b": "test"}, "2": {"a": "test", "b": "train"}},
            "measurements": [{"id": "a", "prediction_windows": 9}, {"id": "b", "prediction_windows": 11}],
        }
        put(self.baseline / "run-spec.json", self.fixed)
        for fold in (1, 2):
            put(self.baseline / f"fold-{fold}.json", {"fold": fold})
        put(self.payload / "data/manifests/S01.json", {"acquisition_status": "acquired", "files": []})
        with patch.object(queue, "CASES", ((self.case.source, self.case.stem, self.case.method),)):
            self.plan = queue.Plan(self.payload)

    def fold(self, phase, number):
        return next(fold for fold in self.plan.folds if (fold.phase, fold.number) == (phase, number))

    def stage(self, fold, weight=2.0):
        shard = fold.staging(self.staging)
        train_source = queue.PROJECT / "biowm" / "bergen_benchmark.py"
        fixed = {**self.fixed, "methods": [self.case.method],
                 "source_code_sha256": {train_source.name: sha256(train_source.read_bytes()).hexdigest()},
                 "baseline_protocol_sha256": sha256((self.baseline / "run-spec.json").read_bytes()).hexdigest()}
        put(shard / "run-spec.json", fixed)
        put(shard / "runtime-lock.json", {"device": "cuda", "deterministic_algorithms": True,
                                         "cuda": {"device_name": "NVIDIA H100 80GB HBM3", "allow_tf32": False}})
        put(shard / f"fold-{fold.number}.json", {"fold": fold.number})
        score = {self.case.method: 0.4}
        metrics, checkpoint = fold.artifacts
        split = self.fixed["splits"][str(fold.number)]
        ranked = {name: {"methods": {self.case.method: {"normalized_mae": 0.4}}}
                  for name, role in split.items() if role == "test"}
        groups = "condition_replicate_scores" if self.case.source == "S01" else "acquisition_scores"
        put(shard / metrics, {"fold": fold.number, "fold_nmae": score, groups: ranked,
                              "train_center": [0], "train_scale": [1]})
        torch.save({"method": self.case.method, "fold": fold.number,
                    "state_dict": {"value": torch.tensor([weight])},
                    "feature_center": [0], "feature_scale": [1]}, shard / checkpoint)
        put(shard / "summary.json", {"source": self.case.source, "task": "A1", "variant": "fixture",
                                     "folds": {str(fold.number): score}})

    def test_legacy_phase_lock_and_merge(self):
        primary = self.fold("primary", 1)
        replay = self.fold("replay", 1)
        destination = self.plan.directory(primary)
        self.stage(primary)
        put(destination / primary.artifacts[0], {"partial": True})
        log = destination.parent / "h100-logs" / f"{destination.name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("S01 B07 fold 1 fitting 9 windows on cuda\n", encoding="utf-8")
        with queue.lock_file(destination / ".lock"):
            changed, busy = queue.reconcile_outputs(self.plan, self.staging)
            self.assertEqual(busy, {(self.case, "primary"): 1})
            self.assertFalse(changed)
            self.assertFalse(primary.has_artifacts(destination))
            self.assertFalse(queue.valid_ready(replay, self.plan, self.staging, set(), busy))
            self.assertTrue(queue.valid_ready(self.fold("primary", 2), self.plan, self.staging, set(), busy))
        changed, busy = queue.reconcile_outputs(self.plan, self.staging)
        self.assertFalse(changed)
        self.assertTrue(primary.has_artifacts(destination))
        self.assertEqual(queue.read_document(destination / primary.artifacts[0])["fold"], primary.number)
        self.assertTrue(queue.valid_ready(replay, self.plan, self.staging, set(), busy))
        for fold in self.plan.folds:
            self.stage(fold)
        self.assertTrue(queue.reconcile_outputs(self.plan, self.staging)[0])
        self.assertFalse(self.plan.missing())
        self.assertEqual(queue.read_document(destination / "summary.json"),
                         queue.read_document(self.plan.directory(replay) / "summary.json"))

    def test_mismatched_replay_never_adopted(self):
        self.stage(self.fold("primary", 1))
        self.stage(self.fold("primary", 2))
        replay = self.fold("replay", 1)
        self.stage(replay, weight=5.0)
        with self.assertRaisesRegex(ValueError, "Independent replay mismatch"):
            queue.reconcile_outputs(self.plan, self.staging)
        self.assertFalse(replay.has_artifacts(self.plan.directory(replay)))

    def test_historical_last_fold_completes_run_summary(self):
        historical = self.store / "runtime-source/acp-a1-0600f92/grouped_prefix.py"
        historical.parent.mkdir(parents=True)
        historical.write_text("# Frozen fixture\n", encoding="utf-8")
        digest = sha256(historical.read_bytes()).hexdigest()
        last = self.fold("replay", 1)
        for fold in self.plan.folds:
            if fold != last:
                self.stage(fold)
                spec = fold.staging(self.staging) / "run-spec.json"
                put(spec, {**queue.read_document(spec), "source_code_sha256": {"grouped_prefix.py": digest}})

        with patch.object(queue, "HISTORICAL_PREFIX_SHA256", digest):
            queue.reconcile_outputs(self.plan, self.staging)
            replay = self.plan.directory(last)
            self.assertFalse((replay / "summary.json").exists())
            self.stage(last)
            spec = last.staging(self.staging) / "run-spec.json"
            put(spec, {**queue.read_document(spec), "source_code_sha256": {"grouped_prefix.py": digest}})
            queue.recover_historical_folds(self.plan, self.store, [last.name])
            primary = self.plan.directory(self.fold("primary", 1))
            self.assertEqual(queue.read_document(replay / "summary.json"),
                             queue.read_document(primary / "summary.json"))
            self.assertFalse(self.plan.missing())

    def test_scheduler_retries_and_refills_four_slots(self):
        hits = {}
        running = set()
        events = []
        original = self.plan.folds[:]
        # Use four independent fixture cases with distinct normal entrypoints.
        self.plan.folds = []
        for i in range(4):
            source = f"X{i:02}"
            case = queue.Case(source, f"a1-{i}", "B07")
            fixed = {"source": source, "task": "A1", "variant": "fixture",
                     "splits": self.fixed["splits"]}
            baseline = case.baseline(self.runs)
            put(baseline / "run-spec.json", fixed)
            for record in original:
                put(baseline / f"fold-{record.number}.json", {"fold": record.number})
                self.plan.folds.append(queue.Fold(case, record.phase, record.number, record.windows))
        def start(fold, token, plan, _store, _staging, attempt, _lock):
            self.assertNotIn(token, running)
            running.add(token)
            events.append((fold, token))
            hits[fold] = attempt
            if fold.phase == "replay":
                self.assertTrue(fold.has_artifacts(fold.case.directory(plan.runs, "primary")))
            code = 1 if len(events) == 1 else 0
            child = Mock()
            child.pid = len(events) + 100
            child_done = False

            def finish():
                nonlocal child_done
                if not child_done:
                    running.remove(token)
                    if code == 0:
                        self.case = fold.case
                        self.baseline = fold.case.baseline(self.runs)
                        self.fixed = queue.read_document(self.baseline / "run-spec.json")
                        self.stage(fold)
                    child_done = True
                return code

            child.poll.side_effect = finish
            return child

        def publish(plan, _store):
            done = all((case.directory(plan.runs, phase) / "summary.json").is_file()
                       for case in plan.cases for phase in queue.PHASES)
            return 0 if done else 3

        with (patch.object(queue, "start_fold", side_effect=start),
              patch.object(queue, "publish", side_effect=publish),
              patch.object(queue.time, "sleep"), redirect_stdout(StringIO())):
            self.assertEqual(queue.execute(self.plan, ("A", "B", "C", "D"), self.store, 17), 0)

        self.assertEqual({token for _, token in events[:4]}, {"A", "B", "C", "D"})
        self.assertEqual(hits[events[0][0]], 2)
        self.assertEqual(len(events), 17)
        self.assertEqual(queue.read_document(self.store / "acp4-status.json")["status"], "completed")

    def test_single_fold_runner_ordinary_and_s02(self):
        resume_spec = spec_from_file_location("resume_h100", Path(__file__).with_name("resume_h100_folds.py"))
        resume = module_from_spec(resume_spec)
        resume_spec.loader.exec_module(resume)

        def check(source, runner):
            fixed = {**self.fixed, "source": source}
            if source == "S02":
                fixed["files"] = [{"member": f"recordings/{row['id']}.csv", "windows": row["prediction_windows"]}
                                  for row in fixed.pop("measurements")]
            baseline = self.runs / source / "a1-fixture-v1"
            put(baseline / "run-spec.json", fixed)
            stage = self.store / f"stage-{source}"
            method = "B07"
            score_key = queue.Case(source, "a1-fixture", method).score_key

            def fake_run(baseline, manifest, output, method, _workers_or_device):
                if source == "S02":
                    protocol, _ = runner.load_frozen(baseline, manifest)
                    ids = tuple(map(int, protocol["splits"]))
                else:
                    protocol = fixed
                    ids = tuple(i for i, _ in runner.enumerate(protocol["splits"].values(), start=1))
                self.assertEqual(ids, (2,))
                runner.write_json(output / "run-spec.json", protocol, freeze=True)
                fold = ids[0]
                runner.write_json(output / f"{method}.fold-{fold}.metrics.json",
                                  {"fold": fold, score_key: {method: 0.4}})
                torch.save({"method": method, "fold": fold, "state_dict": {"x": torch.tensor([1.0])}},
                           output / f"{method}.fold-{fold}.pt")
                if source != "S02":
                    put(output / f"fold-{fold}.json", {"fold": fold})
                runner.write_json(output / "summary.json", {"source": source, "task": "A1",
                                  "variant": "fixture", "folds": {str(fold): {method: 0.4}}})

            put(baseline / "fold-2.json", {"fold": 2})
            with (patch.object(runner, "run", side_effect=fake_run),
                  patch.object(runner, "load_frozen", return_value=(fixed, []))):
                resume.resume_prefix(self.payload, source, "a1-fixture", "B07", False, fold=2, stage=stage)
            self.assertEqual(queue.read_document(stage / "run-spec.json")["splits"], fixed["splits"])
            self.assertEqual(set(queue.read_document(stage / "summary.json")["folds"]), {"2"})
            self.assertFalse((self.runs / source / "a1-fixture-B07-h100-v1").exists())

        check("S01", prefix_models)
        check("S02", s02_models)

    def test_staged_s06_uses_its_frozen_a1_adapter(self):
        resume_spec = spec_from_file_location("resume_h100", Path(__file__).with_name("resume_h100_folds.py"))
        resume = module_from_spec(resume_spec)
        resume_spec.loader.exec_module(resume)
        primary = self.runs / "S06/a1-figure3-B07-h100-v1"
        module = queue.PROJECT / "biowm/s06_benchmark.py"
        put(primary / "run-spec.json", {"source_code_sha256": {module.name: sha256(module.read_bytes()).hexdigest()}})
        self.assertEqual(prefix_models.Registry.load().by_source["S06"]["adapter"]["entrypoint"],
                         "biowm.s06_a4_adapter:adapter")
        with resume.staged_a1_adapter(self.payload, "S06", primary, prefix_models, self.staging):
            registry = prefix_models.Registry.load()
            self.assertEqual(registry.by_source["S06"]["adapter"]["entrypoint"], "biowm.s06_benchmark:adapter")
            self.assertEqual(type(registry.dataset_adapter("S06")).__name__, "S06")
        self.assertEqual(prefix_models.Registry.load().by_source["S06"]["adapter"]["entrypoint"],
                         "biowm.s06_a4_adapter:adapter")

    def test_idle_recovery_respects_original_worker_ownership(self):
        active = self.fold("primary", 1)
        retry = self.fold("replay", 2)
        plan = Mock(folds=[active, retry])
        plan.missing.return_value = [active, retry]
        state = {"workers": {"gpu-a": {"fold": active.name}}, "exhausted": [retry.name]}
        self.assertEqual(queue.idle_recovery_folds(plan, state, {retry.name}), [retry])
        with self.assertRaisesRegex(RuntimeError, "stopped retrying"):
            queue.idle_recovery_folds(plan, state, {active.name})
        plan.missing.return_value.append(self.fold("replay", 1))
        with self.assertRaisesRegex(RuntimeError, "original coordinator still has work"):
            queue.idle_recovery_folds(plan, state, {retry.name})

    def test_handoff_checks_completed_fold_and_process_identity(self):
        primary = self.fold("primary", 1)
        self.stage(primary)
        key = (123, "known-start")

        def local_processes():
            yield key, primary

        def advance():
            # The local trainer owns this directory and writes its own fold in place.
            destination = self.plan.directory(primary)
            destination.mkdir(parents=True, exist_ok=True)
            queue.promote(primary, primary.staging(self.staging), destination, destination, self.baseline)

        calls = iter((local_processes(), local_processes(), iter(())))
        with (patch.object(queue, "running_acp", return_value=True),
              patch.object(queue, "legacy_processes", side_effect=lambda *_: next(calls)),
              patch.object(queue, "process_identity", return_value=key[1]),
              patch.object(queue.os, "kill") as kill,
              patch.object(queue.time, "sleep", side_effect=lambda *_: advance())):
            self.assertEqual(queue.handoff_local(self.plan, self.store), 0)
        kill.assert_called_once_with(key[0], queue.signal.SIGTERM)

    def test_device_mask_rejects_duplicates_mig_and_wrong_count(self):
        for value in ("0,1", "0,0,1,2", "MIG-a,MIG-b,MIG-c,MIG-d"):
            with patch.dict(queue.os.environ, CUDA_VISIBLE_DEVICES=value):
                with self.assertRaises(ValueError):
                    queue.visible_gpus()
        with patch.dict(queue.os.environ, CUDA_VISIBLE_DEVICES="3,1,2,0"):
            self.assertEqual(queue.visible_gpus(), ["3", "1", "2", "0"])

    def test_running_child_keeps_allocation_locked(self):
        lock = self.store / ".acp4-h100.lock"
        with queue.lock_file(lock) as owner:
            child = subprocess.Popen([sys.executable, "-B", "-c", "input()"],
                                     stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, pass_fds=(owner.fileno(),))
        try:
            with queue.lock_file(lock) as contender:
                self.assertIsNone(contender)
        finally:
            child.communicate(b"finished\n", timeout=5)
        with queue.lock_file(lock) as owner:
            self.assertIsNotNone(owner)

    def test_remote_reader_accepts_only_fresh_running_four_gpu_record(self):
        path = self.store / "acp4-status.json"
        now = datetime.now(timezone.utc)
        value = {"status": "running", "host": "other-node", "allocated_gpus": 4, "workers": {},
                 "updated_utc": now.isoformat()}
        put(path, value)
        self.assertEqual(remote_allocation(self.store), value)
        self.assertFalse((self.store / ".acp4-h100.lock").exists())
        put(path, {**value, "updated_utc": (now - timedelta(seconds=181)).isoformat()})
        self.assertIsNone(active_allocation(self.store))
        put(path, {**value, "status": "stopped"})
        self.assertIsNone(active_allocation(self.store))

    def test_cci_record_protects_canonical_phase_without_local_flock(self):
        fold = self.fold("primary", 1)
        self.stage(fold)
        queue.write_cci_status(self.store, {(111, "started"): self.fold("primary", 2)})
        changed, busy = queue.reconcile_outputs(self.plan, self.staging)
        self.assertFalse(changed)
        self.assertEqual(busy, {(self.case, "primary"): 2})
        self.assertFalse(fold.has_artifacts(self.plan.directory(fold)))
        queue.write_cci_status(self.store, {})
        self.assertFalse(queue.reconcile_outputs(self.plan, self.staging)[1])
        self.assertTrue(fold.has_artifacts(self.plan.directory(fold)))

    def test_coordinator_directory_blocks_second_claim(self):
        with queue.claim_allocation(self.store):
            with self.assertRaisesRegex(RuntimeError, "coordinator directory"):
                with queue.claim_allocation(self.store):
                    self.fail("Duplicate coordinator was admitted")
        with queue.claim_allocation(self.store):
            self.assertTrue((self.store / ".acp4-coordinator").is_dir())
        self.assertFalse((self.store / ".acp4-coordinator").exists())

    def test_workers_yield_same_fold_after_cci_writes_verified_result(self):
        spec = spec_from_file_location("resume_h100", Path(__file__).with_name("resume_h100_folds.py"))
        resume = module_from_spec(spec)
        spec.loader.exec_module(resume)
        primary = self.fold("primary", 1)
        self.stage(primary)
        queue.reconcile_outputs(self.plan, self.staging)
        with patch.object(resume, "active_allocation", return_value={"host": "remote"}):
            with self.assertRaises(SystemExit) as yielded:
                resume.resume_prefix(self.payload, "S01", "a1-fixture", "B07", False)
        self.assertEqual(yielded.exception.code, 75)

        with (patch.object(resume, "cci_fold_active", side_effect=(True, True, False)),
              patch.object(resume, "sleep"), patch.object(prefix_models, "run") as train):
            resume.resume_prefix(self.payload, "S01", "a1-fixture", "B07", False,
                                 fold=1, stage=self.store / "duplicate")
        train.assert_not_called()
        self.assertFalse((self.store / "duplicate").exists())


if __name__ == "__main__":
    unittest.main()
