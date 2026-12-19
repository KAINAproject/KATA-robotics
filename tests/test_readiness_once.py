import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from kata import modules
from kata.dispatch import SkillDispatcher
from kata.tasks import TaskRunner


class ReadinessTest(unittest.TestCase):
    def run_failure(self, decision, *, checkpoint=True, grasp=None):
        library = Path(modules.__file__).resolve().parents[1] / "library"
        runs = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(modules, "RUNS", runs))
        self.enterContext(patch.object(modules, "MODE", "live"))
        directory = runs / str(uuid4())
        (directory / "step-1").mkdir(parents=True)

        class Dispatcher(SkillDispatcher):
            def __call__(self, skill, profile, mode, output, stop, progress):
                job = dict(run_id=directory.name, mode=mode, step=1, profile=profile.stem)
                if checkpoint:
                    self.review_checkpoint(job, "IK 2.48 mm", "再計測")
                    second = self.review_checkpoint(job, "IK 2.40 mm", "再計測")
                    if second["decision"] == "can_continue":
                        raise AssertionError("retry approved twice")
                raise RuntimeError("IK 2.40 mm")

        def request(method, url, job, **kwargs):
            if job["operation"] == "assess-task-readiness":
                return dict(state="ready", decision=decision, reason="判定結果")
            return dict(stamp_ns=42, jpeg="image")

        runner = TaskRunner(library, runs, "live", Dispatcher(library))
        self.addCleanup(runner.close)
        runner.current = dict(state="running", task="sadocompletev2.6", mode="live",
                              action="start", run_id=directory.name, results=[])
        args = {"measured_grasp": grasp} if grasp else {}
        with patch("kata.dispatch.request_json", request):
            runner._run({}, [dict(skill="replay-taught-section", profile="sadocomplete", args=args)], False, directory)
        if grasp:
            self.assertEqual(runner.current["state"], "error")
            self.assertFalse((directory/"qwen-readiness.json").exists())
            return
        events = [json.loads(line) for line in (directory/"skill-calls.jsonl").read_text().splitlines()]
        for skill in ("observe-current-d435", "assess-task-readiness"):
            calls = [e for e in events if e["skill"] == skill]
            self.assertEqual([e["event"] for e in calls], ["call", "return"])
            self.assertEqual(calls[0]["id"], calls[1]["id"])
        self.assertIn("IK 2.40 mm", runner.current["message"])
        return runner.current["readiness"]

    def test_failed_retry_does_not_repeat_or_reauthorize(self):
        review = self.run_failure("can_continue")
        self.assertEqual(review["decision"], "human_check")
        self.assertEqual(review["checkpoint_review"]["decision"], "can_continue")

    def test_negative_review_survives_stop(self):
        self.assertEqual(self.run_failure("needs_adjustment")["decision"], "needs_adjustment")

    def test_grasp_failure_does_not_trigger_unconditional_review(self):
        for grasp in ("chasen", "left-cup", "kettle"):
            self.run_failure("human_check", checkpoint=False, grasp=grasp)

    def test_terminal_only_still_checks_once(self):
        self.assertEqual(self.run_failure("human_check", checkpoint=False)["decision"], "human_check")

    def test_stop_interrupts_pending_review_http(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Event, Thread
        from kata.http_client import request_json as http_request

        started, release = Event(), Event()

        class SlowReview(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                started.set()
                release.wait(5)

        library = Path(modules.__file__).resolve().parents[1] / "library"
        runs = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(modules, "RUNS", runs))
        self.enterContext(patch.object(modules, "MODE", "live"))
        directory = runs / str(uuid4())
        (directory / "step-1").mkdir(parents=True)

        class Dispatcher(SkillDispatcher):
            def __call__(self, *args):
                raise RuntimeError("IK")

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), SlowReview))
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)

        def request(method, url, job, **kwargs):
            if job["operation"] == "assess-task-readiness":
                return http_request(method, f"http://127.0.0.1:{server.server_port}/", job, **kwargs)
            return dict(stamp_ns=42, jpeg="image")

        runner = TaskRunner(library, runs, "live", Dispatcher(library))
        runner.current = dict(state="running", task="sadocompletev2.6", mode="live",
                              action="start", run_id=directory.name, results=[])
        worker = Thread(target=runner._run, args=({}, [dict(skill="replay-taught-section",
                        profile="sadocomplete")], False, directory))
        runner.worker = worker
        with patch("kata.dispatch.request_json", request):
            worker.start()
            self.assertTrue(started.wait(2))
            runner.cancel(directory.name)
            worker.join(1)
            self.assertFalse(worker.is_alive())
            self.assertEqual(runner.current["state"], "stopped")
            self.assertEqual(runner.current["readiness"]["state"], "stopped")
