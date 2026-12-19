"""Exercise v2.9 through the actual task planner, IK and closure with in-memory motion only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from kata import taught
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.grasp_geometry import DEPTH_LANDMARKS, grasp_window
from kata.skill_dialog import SkillJob
from kata.task_plan import configured_teaching, teaching_choices, teaching_plan
from kata.tasks import TaskCatalog, TaskRunner, read
from kata.trajectory import taught_replay, vs12
from policies.reference_replay.pinocchio_ik import ARM_INDICES, TablePinocchioIK

TASK = "sadocompletev2.9"
LIBRARY = Path(__file__).resolve().parents[1] / "library"


def plan(cat, task, config):
    source = cat.verified_annotation(task)
    choices = teaching_choices(source, config, cat.skills)
    decision, ik = configured_teaching(task, source, choices, cat.skills)
    return teaching_plan(task, source, choices, decision, ik)


class FakeMotion:
    def __init__(self):
        self.segments = []
        self.ns = 1

    def check(self):
        pass

    def segment(self, label, path, clock, **kwargs):
        assert np.isfinite(path).all() and len(clock) == len(path) and (np.diff(clock) > 0).all()
        if self.segments:
            np.testing.assert_allclose(path[0], self.last_receipt["command"], atol=1e-6)
        self.segments.append((label, path.copy(), clock.copy(), kwargs))
        self.ns += int((clock[-1] - clock[0]) * 1e9) + 1
        self.last_receipt = dict(command=path[-1].tolist(), sent_ns=self.ns)


def simulated_feedback(motion, settings, *, after):
    for _ in range(round(settings["settle_seconds"] * 50)):
        motion.ns = max(motion.ns, after) + 20_000_000
        yield np.array(motion.last_receipt["command"]), motion.ns


class Rehearsal:
    def __init__(self, root):
        self.root = root
        cat = TaskCatalog(LIBRARY)
        self.cfg = cat.profile_config(TASK, "sadocomplete")
        self.solver = TablePinocchioIK(np.eye(4), self.cfg["ik"])
        self.steps = plan(cat, cat.tasks[TASK], self.cfg)[1]
        job = SkillJob(dict(step=1, mode="live", inputs={"plan": 1}), None)
        job.artifact_directory = root
        (root / "step-1").mkdir()
        taught_replay.prepare(job, self.cfg)
        self.data = taught_replay.load(job, self.cfg)

    def run(self, name, *, xyz=None, normal=(.028, .003, .999603), offset=.4365,
            feedback=simulated_feedback, motion=None):
        config = self.cfg
        action = vs12.TOOLS[name]
        step = next(s for s in self.steps if s["action_ids"] == [action] and s["skill"] == "replay-taught-section")
        args = step["args"]
        first = args["first_frame"]
        start = self.data[1][first]
        if xyz is None:
            xyz = (taught.caddy_reference(config)["lid_xyz_m"] if name == "caddy" else
                   grasp_window(taught.grasp_profile(config, "live"), name)["reference_object_xyz_m"])
        motion = motion or FakeMotion()

        def observe(skill, **kwargs):
            assert skill == "observe-grasp-" + ("utensil" if name in ("chasen", "chakin") else name)
            return dict(target=name, side="left" if name == "kettle" else "right",
                        landmark=DEPTH_LANDMARKS[name], frame=config["ee_frame"], run_id="test",
                        camera="d435", source="fixed_depth", session_id="s", monotonic_ns=motion.ns + 1,
                        sequence=1, xyz_m=list(xyz), quality=dict(table_plane=dict(normal=list(normal), plane_offset=offset)))

        job = SkillJob(dict(step=action, mode="live", run_id="test", args=args,
                            inputs=dict(plan=1, last_motion_receipt=dict(
                                frame=first, sent_ns=1, command=start.tolist()))), observe)
        job.artifact_directory = self.root
        folder = self.root / f"step-{action}"
        folder.mkdir(exist_ok=True)
        with patch.object(vs12, "fresh_feedback", feedback), patch("kata.trajectory.cup_fingers.wait_for_thumb"):
            result = taught_replay.replay(job, config, None, motion=motion, prepared=self.data)
        return result, motion, read(folder / f"{name}-vs12.json")


class VS12Test(TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.scene = Rehearsal(Path(folder.name))

    def test_ik_then_terminal_then_closure(self):
        for name in vs12.TOOLS:
            with self.subTest(name=name):
                result, motion, report = self.scene.run(name)
                self.assertIn("fixed_" + name, result["outputs"])
                self.assertTrue(report["converged"])
                self.assertLessEqual(report["position_error_m"], .005)
                self.assertLess(np.linalg.norm(np.subtract(report["entry_m"], report["pregrasp_m"])), .001)
                corrections = [p for label, p, _, _ in motion.segments if label == name + "_vs12"]
                self.assertGreater(len(corrections), 0)
                hand = int(name == "kettle")
                arm = ARM_INDICES[hand]
                for path in corrections:
                    np.testing.assert_array_equal(np.delete(path[0], arm), np.delete(path[1], arm))
                    self.assertLessEqual(np.max(np.abs(path[1]-path[0])), .045001)
                    xyz = np.stack([self.scene.solver.forward(q)[hand, :3, 3] for q in path])
                    self.assertLessEqual(np.linalg.norm(xyz[1]-xyz[0]), .002551)
                _, closing, _, kwargs = motion.segments[-1]
                self.assertLess(np.max(np.ptp(closing[:5, arm], axis=0)), 1e-6)
                fingers = slice(hand*19+7, hand*19+19)
                self.assertGreater(np.ptp(closing[:, fingers], axis=0).max(), .1)
                if name == "caddy":
                    np.testing.assert_allclose(kwargs["caddy_guard"]["targets_xyz_m"][0], report["target_xyz_m"])
                    np.testing.assert_allclose(result["outputs"]["caddy_grasp_target_m"], report["target_xyz_m"])
                if name in vs12.MIN_HEIGHT:
                    self.assertGreaterEqual(min(r["height_m"] for r in report["updates"]), vs12.MIN_HEIGHT[name])

    def test_whisk_side_entry_and_thumb_handoff(self):
        for center in ([.419289, -.040906, -.358881], [.386410, -.044640, -.359276]):
            with self.subTest(center=center):
                result, motion, report = self.scene.run("chasen", xyz=center)
                frame = vs12.observation(result["outputs"]["fixed_chasen"], self.scene.cfg["chasen_vs12"], 1)
                ik = motion.segments[0][1]
                self.assertGreaterEqual(frame.height(np.array(report["entry_m"])), .083)
                self.assertGreater(min(vs12.whisk_entry.clearance(self.scene.solver, q, frame)
                                       for q in ik[::4]), .005)
                self.assertGreaterEqual(motion.segments[-1][1][:, 16].min(), ik[-1, 16] - 1e-6)
                self.assertTrue(report["converged"])

    def test_no_feedback_no_closure(self):
        motion = FakeMotion()
        with self.assertRaises(ObservationUnavailable):
            self.scene.run("chakin", motion=motion, feedback=lambda *args, **kwargs: iter(()))
        self.assertEqual(len(motion.segments), 1)

    def test_stalled_palm_warns_without_review_and_holds_arm_during_closure(self):
        def stalled(motion, settings, *, after):
            for _, stamp in simulated_feedback(motion, settings, after=after):
                yield motion.segments[0][1][-1].copy(), stamp
        for name in vs12.TOOLS:
            with self.subTest(name=name):
                motion = FakeMotion()
                with patch.object(taught_replay, "visual_decision") as review:
                    _, motion, report = self.scene.run(name, motion=motion, feedback=stalled)
                review.assert_not_called()
                self.assertTrue(report["stationary"])
                self.assertEqual(report["warning"], report["position_error_m"] > report["position_tolerance_m"])
                self.assertLessEqual(len(report["updates"]), 6)
                hand = int(name == "kettle")
                closing = motion.segments[-1][1]
                self.assertLess(np.max(np.ptp(closing[:5, ARM_INDICES[hand]], axis=0)), 1e-6)

    def test_low_whisk_feedback_requires_full_stationary_window(self):
        motion = FakeMotion()
        motion.last_receipt = dict(command=[0.] * 38)
        solver = self.scene.solver
        goal = solver.forward(np.zeros(38))[0, :3, 3].copy()
        frame = vs12.Frame(np.zeros(3), np.eye(3), .060 - goal[2], .061)
        goal[2] += .002
        with patch.object(vs12, "fresh_feedback", simulated_feedback):
            _, stamp = vs12.feedback(motion, self.scene.cfg, solver, 0, frame, 1,
                                     settle=True, goal=goal)
        self.assertGreaterEqual(stamp, 300_000_000)

    def test_low_measured_cloth_stops_before_closing(self):
        motion = FakeMotion()
        def below(motion, settings, *, after):
            for q, stamp in simulated_feedback(motion, settings, after=after):
                if len(motion.segments) == 2:
                    # A drop after the first valid VS command must stop the next update.
                    pose = self.scene.solver.forward(q)[0]
                    pose[2, 3] -= .065
                    q = self.scene.solver.solve(pose, q, q, 0)[0]
                yield q, stamp
        with self.assertRaisesRegex(GraspNotConverged, "高さ"):
            self.scene.run("chakin", motion=motion, feedback=below)
        self.assertEqual(len(motion.segments), 2)

    def test_out_of_range_prediction_stops(self):
        motion = FakeMotion()
        with patch.object(vs12, "predict", return_value=np.array([1., 0., 0.])), self.assertRaises(GraspNotConverged):
            self.scene.run("kettle", motion=motion)
        self.assertEqual(len(motion.segments), 1)

    def test_hash_and_minimum(self):
        rule = self.scene.cfg["chakin_vs12"]
        for wrong in (dict(sha256="0"*64), dict(min_ee_height_m=.084)):
            with self.assertRaises(ValueError):
                vs12.load_model("chakin", {**rule, **wrong})
        with self.assertRaises(GraspNotConverged):
            vs12.Frame(np.zeros(3), np.eye(3), 0., .085).check(np.array([0., 0., .08499]))

    def test_raw_depth_and_stale_observation(self):
        shot = dict(xyz_m=[0., 0., .2], measured_xyz_m=[0., 0., .1], camera="d435", source="fixed_depth",
                    monotonic_ns=4, quality=dict(table_plane=dict(normal=[0., 0., 1.], plane_offset=0.)))
        frame = vs12.observation(shot, {}, 3)
        self.assertEqual(frame.origin[2], .1)
        for bad in (dict(monotonic_ns=3), dict(selection="initial_fallback"), dict(quality={})):
            with self.assertRaises(ObservationUnavailable):
                vs12.observation({**shot, **bad}, {}, 3)

    def test_task_snapshots(self):
        for mode, overrides, names in [(None, {}, set(vs12.TOOLS)), ("ik", {}, set()),
                                       ("ai", {"3": "ik", "13": "ik"}, {"chakin", "chasen"})]:
            with self.subTest(mode=mode), TemporaryDirectory() as tmp, patch("kata.tasks.Thread") as worker:
                runner = TaskRunner(LIBRARY, Path(tmp), "live", None, planner=True)
                ui = next(t for t in runner.status()["tasks"] if t["id"] == TASK)
                self.assertEqual(ui["vs12_actions"], [3, 9, 11, 13])
                self.assertEqual(ui["dp3_actions"], [])
                run = runner.start(TASK, "start", str(uuid4()), action_ids=[3, 9, 11, 13],
                                   refinement_mode=mode, action_refinement_modes=overrides)
                task = worker.call_args.kwargs["args"][0]
                root = Path(tmp) / run["run_id"]
                config = read(root / "profiles/sadocomplete.json")
                self.assertEqual({k for k in config if k.endswith(("_vs12", "_dp3"))}, {n+"_vs12" for n in names})
                actions, steps = plan(runner.catalog, task, config)
                runner.planner = lambda *_: dict(schema="kata-task-plan-v1", task=TASK, model="test",
                                                 input_sha256="test", actions=actions, steps=steps)
                steps, _ = runner._accept_plan(task, [], root)
                self.assertEqual([s["action_ids"][0] for s in steps if s["skill"] == "replay-taught-section"],
                                 [3, 9, 11, 13])
