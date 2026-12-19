import io
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import time_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from kata import modules
from kata.dispatch import SkillDispatcher
from kata.foxglove_scene import RunView
from kata.skill_trace import QwenTrace
from kata.task_understanding import TaskUnderstanding

ROOT = Path(__file__).resolve().parents[1]


class QwenHistoryTest(unittest.TestCase):
    def setUp(self):
        self.runs = Path(self.enterContext(TemporaryDirectory()))
        self.run = dict(run_id=str(uuid4()), mode=modules.MODE, state="error", step=2,
                        started_ns=time_ns(), diagnosis=dict(state="analyzing"))
        self.directory = self.runs / self.run["run_id"]
        self.directory.mkdir()
        modules.write(self.directory / "state.json", self.run)
        self.enterContext(patch.object(modules, "RUNS", self.runs))
        ref = dict(anchors=dict(table=[]), ee_frame="root", commands_rad=[[]])
        self.view = RunView(ref, None, {}, self.runs)

    def history(self, run):
        self.view.update(run)
        return self.view.skill_calls(run)

    def test_post_failure_requests_appear_under_the_diagnosing_skill_while_waiting(self):
        dispatcher = SkillDispatcher(ROOT / "library")
        service = TaskUnderstanding()
        moves = [dict(id="wrist_pitch_plus15", label="手首を動かす")]
        replies = [dict(cause="観測", uncertainty="欠測"), dict(choices=[dict(id=moves[0]["id"], why="確認")])]
        pending = []

        def respond(method, url, payload, timeout):
            self.assertTrue(url.endswith("/api/chat"))
            calls = self.history(self.run)
            parent, child = calls[0], calls[-1]
            self.assertEqual((parent["skill"], child["parent"], child["state"]),
                             ("diagnose-robot-motion", parent["id"], "running"))
            self.assertEqual(payload["keep_alive"], -1)
            self.assertEqual(payload["options"]["num_predict"], 224 if pending else 160)
            pending.append(child["name"])
            return dict(model="model", done_reason="stop", message=dict(content=json.dumps(replies.pop(0))))

        self.enterContext(patch("kata.dispatch.request_json", side_effect=lambda m,u,j,timeout: service.handle(j["operation"], j)))
        self.enterContext(patch("kata.recovery_evidence.collect", return_value=({"side":"left"}, ["test-image"], moves)))
        self.enterContext(patch("kata.task_understanding.installed_model", return_value=dict(name="model", digest="revision")))
        self.enterContext(patch("kata.http_client.request_json", side_effect=respond))
        job = dict(run_id=self.run["run_id"], mode=modules.MODE, step=2, args={})
        self.assertEqual(dispatcher.invoke("diagnose-robot-motion", job)["state"], "ready")
        self.assertEqual(len(pending), 2)
        self.assertIn("止まった原因", pending[0])
        self.assertIn("再試行する関節動作", pending[1])
        dispatcher.invoke("diagnose-robot-motion", job)  # Cached diagnosis.
        qwen = [c for c in self.history(self.run) if c["module"] == "qwen-model"]
        self.assertEqual([(c["name"], c["state"]) for c in qwen], [(name, "return") for name in pending])
        self.assertNotIn("test-image", (self.directory / "skill-calls.jsonl").read_text())

    def test_background_request_survives_a_run_change_only_while_it_overlaps(self):
        idle = dict(state="idle")
        trace = QwenTrace.background(self.runs)
        with trace.call("事前準備"):
            first, = self.history(idle)
            self.assertTrue(first["background"])
            self.run["started_ns"] = time_ns()
            overlapping, = self.history(self.run)
            self.assertEqual((overlapping["id"], overlapping["state"]), (first["id"], "running"))
        self.assertEqual(self.history(self.run)[0]["state"], "return")
        next_run = dict(self.run, run_id=str(uuid4()), started_ns=time_ns())
        self.assertEqual(self.history(next_run), [])

    def test_teaching_history_skips_cached_windows_and_records_request_errors(self):
        submit = runpy.run_path(str(ROOT / "scripts/infer-teaching-events"))["submit"]
        args = SimpleNamespace(model="model", digest="revision", endpoint="http://localhost",
                               trace=QwenTrace(self.directory / "skill-calls.jsonl"), task_label="教示")
        def stream(request, timeout):
            self.assertEqual(self.history(dict(self.run, state="running"))[-1]["state"], "running")
            return io.BytesIO(b'{"message":{"content":"{}"},"done":true,"done_reason":"stop"}\n')
        request = (args, self.directory / "hold", "prompt", self.directory, [], {}, {}, "の右手の把持を確認する")
        with patch.dict(submit.__globals__, urlopen=stream):
            self.assertEqual(submit(*request), {})
            self.assertEqual(submit(*request), {})
        with patch.dict(submit.__globals__, urlopen=lambda *a, **k: io.BytesIO(b'{"error":"failed"}\n')):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                submit(args, self.directory / "tilt", "prompt", self.directory, [], {}, {}, "の器の傾きを確認する")
        calls = self.history(self.run)
        self.assertEqual([c["state"] for c in calls], ["return", "error"])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
