import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from kata.scene import capture_cup
from kata.detection import NoTarget, ObservationUnavailable, RunSignal, TargetNotDetected, find_target
from kata.journal import CommandJournal
from kata.tasks import Conflict, TaskCatalog, TaskRunner
from policies.reference_replay.execution import CommandStream
from policies.reference_replay.pick_place_vision import choose_component


LIBRARY = Path("/kata/library")


def wait_terminal(runner):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        run = runner.status()["run"]
        if run["state"] not in {"running", "stopping"}:
            return run
        time.sleep(.005)
    raise AssertionError("Task did not finish")


class DetectionTests(unittest.TestCase):
    def test_d435_retries_distinct_frames_and_raises_a_typed_stop(self):
        stop = RunSignal()
        stamps = []
        class Camera:
            def d435_scene(self, *, after_ns, stop):
                stamps.append(after_ns + 1)
                return {"monotonic_ns": stamps[-1], "session_id": 7}
        def missing(*args, **kwargs):
            choose_component(np.empty((0, 3)), lambda _: True, "cup")
        with patch("kata.scene.localize_cup", side_effect=missing):
            with self.assertRaises(TargetNotDetected) as caught:
                capture_cup({"detection_attempts":3,"planning":{}}, Camera(), None, stop, 0, session=7)
        self.assertEqual(stamps, [1, 2, 3])
        self.assertEqual(caught.exception.attempts, 3)
        self.assertIs(stop.failure, caught.exception)
        self.assertTrue(stop.is_set())

    def test_repeated_frame_is_a_camera_error(self):
        with self.assertRaises(ObservationUnavailable):
            find_target("camera", 3, 10, RunSignal(), lambda _: (10, None), lambda _: None)

    def test_user_stop_between_attempts(self):
        stop = RunSignal()
        calls = []
        def missing(frame):
            stop.set()
            raise NoTarget()
        def acquire(t):
            calls.append(t)
            return t + 1, None
        with self.assertRaises(InterruptedError):
            find_target("camera", 3, 0, stop, acquire, missing)
        self.assertEqual(calls, [0])
        self.assertIsNone(stop.failure)


class RunnerTests(unittest.TestCase):
    def test_json_task_runs_two_registered_skills_in_order(self):
        calls = []
        def step(executor, profile, mode, path, stop, progress):
            calls.append((executor["operation"], profile.stem, path.name))
            return {"executor": executor}
        with TemporaryDirectory() as place:
            root = Path(place)
            library = copytree(LIBRARY, root / "library")
            task = {"id":"ordered", "name":"順序の確認", "steps":[
                {"skill":"reference-home-v1","profile":"sadocupyakan-v2"},
                {"skill":"replay-reference","profile":"sadocupyakan-v2"}]}
            (library / "tasks/ordered.json").write_text(json.dumps(task))
            runner = TaskRunner(library, root / "runs", "recorded", step)
            runner.start("ordered", "start", str(uuid4()))
            state = wait_terminal(runner)
            self.assertEqual(state["state"], "complete")
            self.assertEqual(calls, [("home","sadocupyakan-v2","step-1"),
                                     ("reference","sadocupyakan-v2","step-2")])

    def test_existing_cup_skill_steps_expand_into_direct_trajectory_providers(self):
        catalog = TaskCatalog(LIBRARY)
        step = {"skill": "replay-anchored", "profile": "sadocupyakan-v2", "args": {"side": "left"}}
        steps = catalog.expand([step])
        services = [catalog.skills[item["skill"]]["service"] for item in steps]
        self.assertEqual(services, ["trajectory/reference-ik", "trajectory/wrist-dp", "trajectory/reference-ik"])
        self.assertTrue(all(item["args"] == {"side": "left"} for item in steps))
        self.assertEqual(catalog.expand([{"skill":"anchor-replay-v1", "profile":"sadocupyakan-v2"}]),
                         catalog.steps("sadocupyakan-v2", "start"))

    def test_double_start_stop_and_idempotent_replay(self):
        started = Event()
        def step(kind, profile, mode, path, stop, progress):
            started.set()
            stop.wait(5)
            raise InterruptedError()
        with TemporaryDirectory() as place:
            runner = TaskRunner(LIBRARY, Path(place), "recorded", step)
            rid = str(uuid4())
            self.addCleanup(runner.close)
            runner.start("sadocupyakan-v2", "start", rid)
            self.assertTrue(started.wait(1))
            self.assertEqual(runner.start("sadocupyakan-v2", "start", rid)["run_id"], rid)
            with self.assertRaises(Conflict):
                runner.start("sadocupyakan-v2", "home", str(uuid4()))
            with self.assertRaises(Conflict):
                runner.cancel(str(uuid4()))
            runner.cancel(rid)
            self.assertEqual(wait_terminal(runner)["state"], "stopped")
            self.assertEqual(runner.start("sadocupyakan-v2", "start", rid)["state"], "stopped")
            self.assertEqual(TaskRunner(LIBRARY, Path(place), "recorded", step).status()["run"]["run_id"], rid)

    def test_worker_fault_cancels_motion_and_preserves_reason(self):
        def step(kind, profile, mode, path, stop, progress):
            stop.fail(TargetNotDetected("手首DP", 3))
            stream = CommandStream(None, {"command_hz":50}, stop)
            stream.send(np.zeros(38), time.monotonic())  # must exit before touching transport
        with TemporaryDirectory() as place:
            runner = TaskRunner(LIBRARY, Path(place), "live", step)
            runner.start("sadocupyakan-v2", "start", str(uuid4()))
            run = wait_terminal(runner)
            self.assertEqual((run["state"],run["error"]), ("error",{"code":"target_not_detected","source":"手首DP","attempts":3}))
            self.assertEqual(run["results"], [])

    def test_interrupted_run_is_never_replayed_at_boot(self):
        rid = str(uuid4())
        with TemporaryDirectory() as place:
            root = Path(place)
            (root / rid).mkdir()
            (root / rid / "state.json").write_text(json.dumps({"run_id":rid,"state":"running"}))
            (root / "latest.json").write_text(json.dumps({"run_id":rid}))
            runner = TaskRunner(LIBRARY, root, "recorded", None)
            self.assertEqual(runner.status()["run"]["state"], "interrupted")


class JournalTests(unittest.TestCase):
    def test_stalled_logger_preserves_samples_and_refuses_to_block_the_sender(self):
        writing, resume = Event(), Event()
        class SlowSolver:
            def forward(self, joints):
                writing.set()
                if not resume.wait(5):
                    raise TimeoutError("test writer did not resume")
                return np.stack((np.eye(4), np.eye(4)))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "commands.jsonl"
            log = CommandJournal(path, SlowSolver())
            q = np.zeros(38)
            try:
                log.record("test", q, q)
                self.assertTrue(writing.wait(1))
                q[0] = .1
                for _ in range(log.queue.maxsize):
                    log.record("test", q, q)
                with self.assertRaisesRegex(RuntimeError, "fell behind"):
                    log.record("test", q, q)
            finally:
                resume.set()
                log.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[0]["command"][0], 0.)
            self.assertEqual(rows[-1]["command"][0], .1)
            self.assertEqual(len(rows), 251)
