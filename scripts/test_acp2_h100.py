"""Check that the two-card scheduler respects the live CCI and ACP queues."""

import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import drain_cci_for_acp2 as drain
import run_acp2_h100 as acp


class ACP2Tests(unittest.TestCase):
    def test_replacement_keeps_unconfirmed_remote_reservations(self):
        receipt = {"status": "draining", "host": "old-cci", "monitor_host": "new-cci",
                   "reserved": {"M07/A1/B07/primary": 123}}
        self.assertEqual(drain.remote_reservations(receipt, "new-cci", None), receipt["reserved"])
        self.assertEqual(drain.remote_reservations(receipt, "new-cci", "old-cci"), {})

    def test_dispatch_skips_reserved_cci_work_and_the_existing_acp_queue(self):
        with TemporaryDirectory() as directory:
            store = Path(directory)
            plan = Mock(payload=store / "payload")
            plan.missing.return_value = ["owned-by-old-acp"]
            jobs = acp.a4_jobs(plan.payload)
            ready = {job.name: (1,) for job in jobs[:4]}
            reserved = {jobs[0].name: 123, "M07/A1/B07/primary": 234, "M07/A1/B07/replay": 345}
            fork = Mock(side_effect=[Mock(pid=1), Mock(pid=2)])
            with (patch.object(acp, "STORE", store), patch.object(acp, "old_acp_released", return_value=False),
                  patch.object(acp, "cci_handoff", return_value={"reserved": reserved}),
                  patch.object(acp, "finish_m07"), patch.object(acp.A4, "ready", lambda job: ready.get(job.name, ())),
                  patch.object(acp, "available", return_value=True), patch.object(acp, "start_auxiliary", fork),
                  patch.object(acp, "start_fold") as start_a1, patch.object(acp, "status"),
                  patch.object(acp, "stop_workers"), patch.object(acp, "sleep", side_effect=InterruptedError)):
                with self.assertRaises(InterruptedError):
                    acp.execute(plan, ("gpu-0", "gpu-1"), jobs, Mock())
            start_a1.assert_not_called()
            self.assertEqual([(call.args[0], call.args[2]) for call in fork.call_args_list],
                             [(jobs[1].name, "gpu-0"), (jobs[2].name, "gpu-1")])

    def test_acp_waits_for_cci_acknowledgment_before_dispatch(self):
        with TemporaryDirectory() as directory:
            store = Path(directory)
            plan = Mock(payload=store / "payload")
            plan.missing.return_value = ["owned-by-old-acp"]
            with (patch.object(acp, "STORE", store), patch.object(acp, "old_acp_released", return_value=False),
                  patch.object(acp, "status") as status, patch.object(acp, "start_auxiliary") as fork,
                  patch.object(acp, "finish_m07") as finish, patch.object(acp, "sleep", side_effect=InterruptedError)):
                with self.assertRaises(InterruptedError):
                    acp.execute(plan, ("gpu-0", "gpu-1"), acp.a4_jobs(plan.payload), Mock())
            fork.assert_not_called()
            finish.assert_not_called()
            self.assertIn("CCI handoff acknowledgment", status.call_args.args[-1])

    def test_duplicate_two_card_coordinator_cannot_claim_the_queue(self):
        with TemporaryDirectory() as directory:
            store = Path(directory)
            with patch.object(acp, "STORE", store), acp.claim_two():
                with self.assertRaises(FileExistsError), acp.claim_two():
                    self.fail("A second coordinator acquired an active queue")
            self.assertFalse((store / ".acp2-coordinator").exists())

    def test_stale_running_heartbeat_does_not_release_original_acp(self):
        with TemporaryDirectory() as directory:
            store = Path(directory)
            path = store / "acp4-status.json"
            path.write_text(json.dumps({"updated_utc": "2000-01-01T00:00:00+00:00", "status": "running"}))
            with patch.object(acp, "STORE", store):
                self.assertFalse(acp.old_acp_released())
                path.write_text(json.dumps({"status": "completed", "workers": {}}))
                self.assertTrue(acp.old_acp_released())

    def test_scorer_that_started_work_during_the_handoff_resumes(self):
        with (patch.object(drain, "waiting_job", side_effect=[True, True, False]),
              patch.object(drain, "sleeping", return_value=True), patch.object(drain, "command", return_value=["python"]),
              patch.object(drain, "open_process", return_value=123), patch.object(drain.os, "close"),
              patch.object(drain, "proc_state", return_value="T"),
              patch.object(drain.signal, "pidfd_send_signal") as send):
            self.assertFalse(drain.release_waiter(Mock(), 456))
        self.assertEqual([call.args[1] for call in send.call_args_list], [signal.SIGSTOP, signal.SIGCONT])


if __name__ == "__main__":
    unittest.main()
