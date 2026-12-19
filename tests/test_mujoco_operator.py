"""Interactive trials survive a page/server reload and keep commands scoped to one run."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from simulation.trials import TrialConflict, Trials, write_json


class OperatorTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.trials = Trials(self.root)
        self.request = dict(target="chakin", mask="rgb", dx_cm=3, dy_cm=-2, request_id=str(uuid4()))
        patcher = patch("simulation.trials.subprocess.run")
        self.docker = patcher.start()
        self.addCleanup(patcher.stop)
        self.docker.return_value = subprocess.CompletedProcess([], 0, stdout="container-id\n", stderr="")

    def test_start_retry_resume_stop_and_start_again(self):
        active = self.trials.start(self.request)
        args = self.docker.call_args.args[0]
        self.assertIn("compose.mujoco.yaml", Path(args[3]).name)
        self.assertEqual(args[-8:], ["--target", "chakin", "--mask", "rgb", "--dx", "0.03", "--dy", "-0.02"])
        self.assertEqual(self.trials.start(self.request)["id"], active["id"])
        with self.assertRaises(TrialConflict):
            self.trials.start(dict(self.request, request_id=str(uuid4())))
        self.assertEqual(sum("compose" in call.args[0] for call in self.docker.call_args_list), 1)

        resumed = Trials(self.root)
        saved = self.root / active["id"]
        write_json(saved / "progress.json", {"frame": 4})
        self.assertEqual(resumed.status()["progress"]["frame"], 4)
        with self.assertRaises(TrialConflict):
            resumed.stop("stale-id")
        self.assertEqual(resumed.stop(active["id"])["state"], "stopping")
        self.assertTrue((saved / "stop.request").exists())
        write_json(saved / "summary.json", {"status": "stopped"})
        self.assertEqual(resumed.status()["reason"], "stopped")
        self.assertNotEqual(resumed.start(dict(self.request, request_id=str(uuid4())))["id"], active["id"])

    def test_lost_worker_is_reported_and_can_be_retried(self):
        self.trials.start(self.request)
        self.docker.return_value = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        self.assertEqual(self.trials.status()["state"], "failed")
        self.assertEqual(self.trials.start(dict(self.request, request_id=str(uuid4())))["state"], "starting")

    def test_invalid_parameters_do_not_launch(self):
        for changes in ({"dx_cm": float("nan")}, {"dy_cm": True}, {"mask": "other"}, {"target": "unknown"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.trials.start(dict(self.request, **changes))
        self.docker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
