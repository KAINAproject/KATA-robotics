import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kata import taught
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.grasp_geometry import DEPTH_LANDMARKS, grasp_window
from kata.skill_dialog import SkillJob
from kata.tasks import TaskCatalog
from kata.trajectory import artifacts, bowl_placement, kettle_return, taught_replay, utensil_feedback as servo
from kata.utensil_depth import feedback_burst


class FeedbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = TaskCatalog(Path("/kata/library"))
        cls.config = cls.catalog.profile_config("sadocompletev2.6", "sadocomplete")
        recording = taught.trajectory(cls.config)
        cls.original = recording["commands"]
        with TemporaryDirectory() as tmp, patch.object(taught_replay, "step_dir", return_value=Path(tmp)):
            taught_replay.prepare(dict(mode="live", step=1), cls.config)
            _, cls.q, cls.times, _ = taught_replay.load(dict(mode="live", inputs={"plan":1}), cls.config)
        solver = taught_replay.TablePinocchioIK(np.eye(4), cls.config["ik"])
        cls.palms = np.stack([solver.forward(q) for q in cls.q])

    def test_scope(self):
        previous = self.catalog.profile_config("sadocompletev2.5", "sadocomplete")
        self.assertEqual(previous["recorded_height_targets"] + ["chakin"], self.config["recorded_height_targets"])
        previous["recorded_grasp"] = dict(previous["recorded_grasp"], pickup_forearm_offset_deg=21., pickup_forearm_return_frame=1840)
        self.assertEqual(dict(previous, recorded_height_targets=self.config["recorded_height_targets"]),
                         {k:v for k,v in self.config.items() if k != "utensil_feedback"})
        for mode, args in (("recorded", {"ik_grasp":"chasen"}), ("live", {}), ("live", {"ik_grasp":"kettle"})):
            self.assertFalse(servo.enabled(dict(mode=mode, args=args), self.config, args.get("ik_grasp")))

    def test_whisk_roll_preserves_palm_position_and_rejoins(self):
        joint = taught_replay.KAINA_COMMAND_NAMES.index("right_forearm")
        original = self.original
        section = slice(1640, 1841)
        delta = np.rad2deg(self.q[:, joint] - original[:, joint])
        np.testing.assert_allclose(delta[1674:1783], 21., atol=1e-6)
        np.testing.assert_array_equal(delta[:1641], 0.)
        np.testing.assert_array_equal(delta[1840:], 0.)
        np.testing.assert_array_equal(self.q[section, 7:], original[section, 7:])
        solver = taught_replay.TablePinocchioIK(np.eye(4), self.config["ik"])
        before = np.stack([solver.forward(row)[0] for row in original[section]])
        after = self.palms[section, 0]
        self.assertLess(np.linalg.norm(after[:, :3, 3]-before[:, :3, 3], axis=1).max(), .0001)
        self.assertLess(after[1767-1640, 2, 2], before[1767-1640, 2, 2])
        self.assertLess(np.max(np.abs(np.diff(delta[section]))), 1.5)

    def test_burst(self):
        def acquire(t):
            return t+1, dict(monotonic_ns=t+1, sequence=t+1, session_id="s")
        for shift in (.001, .009):
            def burst():
                return feedback_burst("chakin", 0, Event(), acquire,
                                      lambda f: (np.array([shift*f["sequence"], 0., 0.]), {}),
                                      self.config["utensil_feedback"])
            if shift > .004:
                self.assertRaises(ObservationUnavailable, burst)
            else:
                np.testing.assert_allclose(burst()[1][0], [.002, 0., 0.])

    def simulate(self, name, shifts, stale=False, tilt=False, tracking_error=None, initial_z=0., decision="human_check"):
        spec = grasp_window(taught.grasp_profile(self.config, "live"), name)
        first, last = spec["approach_frame"], 1840 if name == "chasen" else 1460
        args = dict(first_frame=first, last_frame=last, ik_grasp=name, observe_utensil=name)
        if name == "chasen":
            args["measured_grasp"] = name
        motion = Mock()
        self.reviews = []
        self.phases = []
        self.paths = []
        self.clock = 1
        self.seq = 1

        def play(label, rows, times, **options):
            self.assertTrue(np.all(np.diff(times)>0))
            self.phases.append(label)
            self.paths.append(rows.copy())
            self.clock += 10**9
            motion.last_receipt = dict(command=rows[-1].tolist(), sent_ns=self.clock)

        def feedback(motion, settings, *, after=None):
            q = np.array(motion.last_receipt["command"])
            if tracking_error is not None:
                solver = taught_replay.TablePinocchioIK(np.eye(4), self.config["ik"])
                pose = solver.forward(q)[0].copy()
                pose[:3, 3] -= tracking_error
                q = solver.solve(pose, q, q, 0, position_tolerance_m=.0001)[0]
            for i in range(1, 21):
                yield q, (after or self.clock)+20_000_000*i

        def ask(skill, **options):
            if skill == "assess-task-readiness":
                self.reviews.append(options)
                if options.get("grasp_review"):
                    review = options["grasp_review"]
                    stamp = review["observed_ns"] + 1
                    return dict(decision=decision, grasp_review=review, wrist_ns=stamp, camera_stamp_ns=stamp)
                return {"decision": decision}
            self.assertEqual(skill, "observe-grasp-utensil")
            xyz = np.array(spec["reference_object_xyz_m"])
            xyz[2] += initial_z
            if self.seq > 1:
                shift = next(shifts)
                xyz += [0., shift, 0.] if np.isscalar(shift) else shift
            self.seq += 3
            return dict(target=name, side="right", landmark=DEPTH_LANDMARKS[name], frame=self.config["ee_frame"],
                        run_id="test", camera="d435", source="fixed_depth", session_id="session",
                        monotonic_ns=options.get("after_ns", self.clock)+(0 if stale and self.seq > 4 else 1),
                        sequence=self.seq, xyz_m=xyz.tolist(), quality=dict(upper_minus_lower_m=[.030 if tilt and self.seq > 4 else .015,0,.028], feedback_sequences=[self.seq-2,self.seq-1,self.seq]))

        motion.segment.side_effect = play
        inputs = dict(last_motion_receipt=dict(frame=first, sent_ns=self.clock, command=self.q[first].tolist()))
        job = SkillJob(dict(mode="live", run_id="test", step=1, args=args, inputs=inputs), ask)
        with TemporaryDirectory() as tmp, patch.object(servo, "step_dir", return_value=Path(tmp)), \
                patch.object(taught_replay, "grasp_review_enabled", return_value=True), \
                patch.object(artifacts, "step_dir", return_value=Path(tmp)), \
                patch.object(servo, "monotonic_ns", return_value=1), \
                patch.object(kettle_return, "fresh_feedback", feedback), \
                patch.object(servo, "fresh_feedback", feedback), patch.object(bowl_placement, "fresh_feedback", feedback):
            result = taught_replay.replay(job, self.config, None, motion=motion,
                                          prepared=({}, self.q, self.times, self.palms))
            self.assertEqual(result["last_frame"], last)
            shot = result["outputs"]["fixed_" + name]
            self.assertEqual(shot["xyz_m"][2], spec["reference_object_xyz_m"][2])
            log = Path(tmp)/"utensil-feedback.json"
            return json.loads(log.read_text()) if log.exists() else None

    def test_chakin_closes_without_depth_rechecks(self):
        self.assertIsNone(self.simulate("chakin", iter(()), initial_z=.014))
        self.assertEqual(self.seq, 4)
        self.assertEqual(self.phases, ["taught_reference", "taught_reference"])
        joint = taught_replay.KAINA_COMMAND_NAMES.index("right_index_pip")
        self.assertGreater(np.ptp(self.paths[-1][:, joint]), .1)

    def test_chakin_warns_and_closes_when_stationary_off_target(self):
        with self.assertLogs(level="WARNING"):
            self.simulate("chakin", iter(()), tracking_error=[.045, 0., 0.])
        self.assertEqual(self.phases, ["taught_reference", "taught_reference"])

    def test_whisk_closes_after_depth_rechecks(self):
        log = self.simulate("chasen", iter([.008]*5))
        self.assertEqual([row["status"] for row in log], ["correcting"] + ["accepted"]*3)
        self.assertEqual(self.phases.count("utensil_alignment"), 1)
        self.assertEqual(self.phases[-1], "taught_reference")
        joint = taught_replay.KAINA_COMMAND_NAMES.index("right_index_pip")
        self.assertGreater(np.ptp(self.paths[-1][:, joint]), .1)

    def enable_optional_feedback(self):
        self.config = dict(self.config, utensil_feedback=dict(
            self.config["utensil_feedback"], targets=["chakin", "chasen"], fixed_targets=[]))

    def test_correct_and_remeasure(self):
        self.enable_optional_feedback()
        for name in ("chakin", "chasen"):
            with self.subTest(name=name):
                log = self.simulate(name, iter([.008]*5))
                self.assertEqual([row["status"] for row in log], ["correcting"] + ["accepted"]*3)
                self.assertEqual(self.phases.count("utensil_alignment"), 1)
                self.assertEqual(self.phases[-1], "taught_reference")

    def test_chakin_logged_first_checkpoint(self):
        self.enable_optional_feedback()
        # Measured tool displacement and nominal-minus-measured palm, in mm.
        shift = np.array([3.142, 4.240, 7.702]) / 1000
        tracking = np.array([8.645, 1.302, 8.515]) / 1000
        log = self.simulate("chakin", iter([shift]*5), tracking_error=tracking, initial_z=.00255)
        np.testing.assert_allclose(log[0]["error_m"], [.011787, .005542, .008515], atol=.00015)
        self.assertEqual([row["status"] for row in log], ["correcting"]*2 + ["accepted"]*3)
        self.assertLessEqual(np.linalg.norm(log[1]["offset_m"]), .010001)

    def test_depth_height_noise_and_real_palm_error(self):
        self.enable_optional_feedback()
        log = self.simulate("chakin", iter([[0., 0., .014]]*3))
        self.assertTrue(all(row["status"] == "accepted" for row in log))
        for tracking in ([0., 0., .013], [.016, 0., 0.]):
            log = self.simulate("chakin", iter([0.]*3), tracking_error=tracking)
            self.assertTrue(log[-1]["warning"])
            self.assertEqual(self.phases[-1], "taught_reference")

    def test_correction_budget_ends_at_stationary_offset(self):
        self.enable_optional_feedback()
        log = self.simulate("chasen", iter([.011, .011, .0031, .0031, .0031, .0031, .0031]))
        self.assertFalse(self.reviews)
        self.assertEqual([e["status"] for e in log[:3]], ["correcting", "correcting", "accepted"])
        self.assertTrue(log[2]["warning"])
        self.assertEqual(self.phases[-1], "taught_reference")

    def test_closure_offset_does_not_request_review(self):
        self.enable_optional_feedback()
        log = self.simulate("chasen", iter([0., 0., .0069]), decision="human_check")
        self.assertFalse(self.reviews)
        self.assertTrue(log[-1]["warning"])
        self.assertNotIn("utensil_alignment", self.phases)
        self.assertEqual(self.phases.count("taught_reference"), 2)

    def test_tilt_stops_approach(self):
        self.enable_optional_feedback()
        with self.assertRaisesRegex(GraspNotConverged, "傾き"):
            self.simulate("chasen", iter([0.]), tilt=True)
        self.assertEqual(self.phases, ["taught_reference"])

    def test_stop_before_closure(self):
        self.enable_optional_feedback()
        for name in ("chakin", "chasen"):
            for shifts, stale, error in (([.020], False, GraspNotConverged), ([0.], True, ObservationUnavailable)):
                with self.subTest(name=name, shifts=shifts):
                    with self.assertRaises(error):
                        self.simulate(name, iter(shifts), stale)
                    self.assertEqual(self.phases.count("taught_reference"), 1)
                    self.assertNotIn("utensil_alignment", self.phases)
