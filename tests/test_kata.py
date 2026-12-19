import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch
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
            def d435_scene(self, *, after_ns, stop, depth_only=False):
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

    def test_sam3_cup_uses_only_masked_depth_from_the_recognized_frame(self):
        config = json.loads((LIBRARY / "profiles/sadocupyakan-v2.json").read_text())
        v, u = np.indices((48, 96))
        cups = ((u - 24)**2 + (v - 24)**2 <= 16**2) | ((u - 71)**2 + (v - 24)**2 <= 16**2)
        above = np.where(cups, .050 + .0015 * (v - 24), 0.)
        xyz = np.stack((.28 + .004 * u, -.21 + .004 * (v - 24), above - .43), axis=-1)
        plane = dict(normal=[0., 0., 1.], plane_offset=.43)
        workspace = np.ones_like(cups)

        frames = [dict(monotonic_ns=i, session_id=1, height=96, width=192, color=color)
                  for i, color in enumerate((b"empty", b"two bowls"), 1)]
        cutoffs = []
        seen = []
        selected = []
        y, x = np.ogrid[:96, :192]
        masks = (np.zeros((96, 192), dtype=bool), (x - 142)**2 + (y - 48)**2 <= 32**2)
        detection = dict(model="facebook/sam3", boxes_px=[[110, 16, 175, 81]])

        def segment(frame):
            seen.append(frame["color"])
            return masks[frame["monotonic_ns"] - 1], detection

        class Camera:
            def d435_scene(self, *, after_ns, stop, depth_only=False):
                cutoffs.append(after_ns)
                return frames[after_ns]

        with patch("policies.reference_replay.pick_place_vision.tabletop_points",
                   return_value=(xyz, workspace, above, plane)) as depth:
            frame, (anchors, quality) = capture_cup(config, Camera(), None, RunSignal(), 0, segment_cup=segment,
                                                   on_mask=lambda frame, pixels: selected.append((frame, pixels)))

        self.assertEqual(cutoffs, [0, 1])
        self.assertIs(frame, frames[1])
        depth.assert_called_once_with(frames[1], None, config["planning"])
        self.assertEqual(seen, [sample["color"] for sample in frames])
        self.assertEqual(quality["cup_detection"], detection)
        np.testing.assert_allclose(anchors["right_cup"][:2, 3], [.564, -.21], atol=.004)
        self.assertEqual([row[0]["monotonic_ns"] for row in selected], [1, 2])
        self.assertIsNone(selected[0][1])
        np.testing.assert_array_equal(selected[1][1], cups & masks[1][::2, ::2])

        # The RGB-D detector can see other dark pixels alongside the cup.
        # Its published region must contain only the component used for the anchor.
        hsv = np.zeros((*cups.shape, 3), np.uint8)
        disc = (u - 24)**2 + (v - 24)**2 <= 16**2
        small_patch = (u - 71)**2 + (v - 24)**2 <= 4**2
        hsv[..., 2] = np.where(disc | small_patch, 50, 240)
        selected.clear()
        with patch("policies.reference_replay.pick_place_vision.tabletop_pixels",
                   return_value=(xyz, hsv, workspace, above, plane)):
            _, (_, quality) = capture_cup(config, Camera(), None, RunSignal(), 0,
                                         on_mask=lambda frame, pixels: selected.append(pixels))
        np.testing.assert_array_equal(selected[0], disc)
        self.assertEqual(selected[0].sum(), quality["right_cup"]["points"])

    def test_repeated_frame_is_a_camera_error(self):
        with self.assertRaises(ObservationUnavailable):
            find_target("camera", 3, 10, RunSignal(), lambda _: (10, None), lambda _: None)

    def test_depth_cup_uses_one_z16_image_and_rejects_missing_or_ambiguous_targets(self):
        config = json.loads((LIBRARY / "profiles/sadocupyakan-v2.json").read_text())
        config["detection_attempts"] = 1
        h, w = 480, 640
        v, u = np.ogrid[:h, :w]
        intrinsics = dict(width=w, height=h, fx=400, fy=400, ppx=320, ppy=240)
        mount = np.diag([1., -1., -1., 1.])
        mount[:3, 3] = [.45, 0, .15]
        camera = Mock()

        def locate(bowls, handover=False, convex=False):
            depth = np.full((h, w), 595, dtype="<u2")
            for cx, cy in bowls:
                rr = ((u-cx)**2 + (v-cy)**2) / 42**2
                depth[rr <= 1] = 575 - 46 * rr[rr <= 1]
                if convex:
                    depth[rr <= 1] = 529 + 46 * rr[rr <= 1]
                depth[cy-2:cy+3, cx-2:cx+3] = 0
            frame = dict(width=w, height=h, depth_z16=depth.tobytes(), depth_scale=.001, depth_stride=2*w,
                         calibration=dict(color_intrinsics=intrinsics, recorded_depth_alignment="color"),
                         monotonic_ns=2, session_id=7)
            camera.reset_mock()
            camera.d435_scene.return_value = frame
            mask = Mock()
            stop = RunSignal()
            try:
                _, (anchors, quality) = capture_cup(config, camera, mount, stop, 1, session=7, handover=handover,
                                                    on_mask=mask, depth_only=True)
            finally:
                camera.d435_scene.assert_called_once_with(after_ns=1, stop=stop, depth_only=True)
            self.assertEqual(quality["cup_detection"]["source"], "depth")
            pixels = mask.call_args.args[1]
            self.assertFalse(np.any(pixels & (depth[::2, ::2] == 0)))
            return anchors, pixels

        right, left = (260, 370), (365, 215)
        for handover, key, point in ((False, "right_cup", right), (True, "handover_cup", left)):
            with self.subTest(handover=handover):
                anchors, pixels = locate([right, left], handover)
                cx, cy = point
                expected = [.45 + (cx-320)*.54/400, -(cy-240)*.54/400, -.402]
                np.testing.assert_allclose(anchors[key][:3, 3], expected, atol=.005)
                self.assertTrue(pixels[cy//2, cx//2+8])
                other_x, other_y = right if handover else left
                self.assertFalse(pixels[other_y//2, other_x//2+8])
        for missing in ([], [left], [right, (440, 370)]):
            with self.subTest(bowls=missing), self.assertRaises(TargetNotDetected):
                locate(missing)
        with self.assertRaises(TargetNotDetected):
            locate([right], convex=True)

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
