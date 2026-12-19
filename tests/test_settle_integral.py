import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from kata.motion_client import RemoteMotion
from kata.trajectory import bowl_placement, cup_fingers, kettle_return, reference_ik


class SettlingTest(TestCase):
    def setUp(self):
        self.config = json.loads(Path('/kata/library/profiles/sadocomplete.json').read_text())
        self.now = 1_000_000_000
        self.commands = []
        stop = Mock(failure=None)
        stop.is_set.return_value = False
        stop.wait.side_effect = lambda dt: self.advance(dt)
        self.motion = RemoteMotion({'mode':'live'}, stop)
        self.motion.last_receipt = dict(sent_ns=self.now-1, command=[0.]*38)
        self.motion.segment = self.segment
        self.solver = Mock()
        self.solver.forward.side_effect = self.forward

    def advance(self, dt):
        self.now += round(dt*1e9)

    def forward(self, q):
        poses = np.stack([np.eye(4), np.eye(4)])
        poses[:,0,3] = q[0] + .1*q[[4,23]]
        return poses

    def segment(self, *args, **kwargs):
        self.fail("Trajectory must not submit its own integral corrections")

    def held_left_arm(self, x, lag=.08):
        from kata.forearm_integral import ArmIntegral
        trim = ArmIntegral(self.config["execution"]["arm_integral"], {})
        nominal = np.zeros(38)
        sent = nominal.copy()
        def sample():
            nonlocal sent
            q = np.zeros(38)
            q[0] = x
            q[23] = sent[23] - lag
            sent = trim.apply(nominal, q, self.now, sent)
            self.commands.append(sent[23])
            return q
        return sample

    def run_check(self, sample, phase="kensui_pour_align"):
        self.motion.feedback_sample = lambda: (sample(), self.now)
        with (patch.object(kettle_return,'monotonic',lambda:self.now/1e9),
              patch.object(kettle_return,'monotonic_ns',lambda:self.now),
              patch('time.monotonic_ns',lambda:self.now)):
            return bowl_placement._confirm_recorded_palm(
                self.motion,self.config,self.solver,1,np.eye(4),.025,
                phase,'建水',angle_tolerance=.175,max_corrections=0)

    def test_alignment_warns_on_still_measured_palm_while_integral_is_active(self):
        with self.assertLogs(level="WARNING") as log:
            check = self.run_check(self.held_left_arm(-.023))
        self.assertEqual(check["observed_ns"], 1_300_000_000)
        self.assertTrue(check["warning"])
        self.assertEqual(len(log.records), 1)
        self.assertLess(max(self.commands), np.deg2rad(5))
        self.assertTrue(check["stationary"])

    def test_kensui_grasp_stops_on_lost_feedback(self):
        from kata.detection import ObservationUnavailable
        def sample():
            self.motion.feedback_sample = lambda: (np.zeros(38), 1_000_000_000)
            return np.zeros(38)
        with self.assertRaises(ObservationUnavailable):
            self.run_check(sample, "kensui_grasp_align")

    def test_late_arrival_waits_for_full_dwell(self):
        def sample():
            q = np.zeros(38)
            q[0] = .030 if self.now < 1_150_000_000 else .02464
            return q
        check = self.run_check(sample)
        self.assertGreaterEqual(check['dwell_ns'],300_000_000)
        self.assertGreaterEqual(check['observed_ns'],1_360_000_000)
        self.assertFalse(self.commands)

    def test_stalled_left_palm_corrects_and_then_holds(self):
        sample = self.held_left_arm(-.018)
        check = self.run_check(sample)
        self.assertFalse(check['corrected'])  # No additional trajectory segment.
        self.assertTrue(check['converged'])
        self.assertGreater(len(self.commands),1)
        self.assertLessEqual(max(self.commands),np.deg2rad(5))
        self.assertGreaterEqual(check['dwell_ns'],300_000_000)

    def test_trajectory_never_injects_forearm_segments(self):
        for forearm in (.08, -.18):
            def sample():
                q = np.zeros(38)
                q[0] = -.03 - .1*forearm
                q[23] = forearm
                return q
            stop_at = self.now + 5_000_000_000
            self.motion.stop.is_set.side_effect = lambda: self.now >= stop_at
            self.assertTrue(self.run_check(sample)["warning"])
            self.assertFalse(self.commands)

    def test_short_timeout_preserves_dwell(self):
        self.config["execution"]["settle_seconds"] = 1
        def sample():
            q = np.zeros(38)
            q[0] = .030 if self.now < 1_150_000_000 else .02464
            return q
        check = self.run_check(sample)
        self.assertTrue(check['converged'])
        self.assertGreaterEqual(check['dwell_ns'], 300_000_000)
        self.assertFalse(self.commands)

    def test_utensils_require_a_new_quiet_window_after_drift(self):
        from kata.trajectory.taught_replay import wait_for_grasp
        for name, radius in (("chakin", .025), ("chasen", .020)):
            with self.subTest(name=name):
                self.config[name+"_dp3"] = dict(stationary_closure=dict(
                    settled_seconds=.3, settled_spread_m=.003, settled_radius_m=radius))
                start = self.now
                def sample():
                    q = np.zeros(38)
                    elapsed = self.now - start
                    q[0] = radius + .001 if elapsed < 100_000_000 else radius - .001
                    if 240_000_000 <= elapsed < 300_000_000:
                        q[0] -= .0031
                    elif elapsed >= 300_000_000 and (elapsed // 20_000_000) % 2:
                        q[0] -= .002
                    return q, self.now
                self.motion.feedback_sample = sample
                with (patch.object(kettle_return, "monotonic_ns", lambda: self.now),
                      patch("time.monotonic_ns", lambda: self.now)):
                    if name == "chakin":
                        _, stamp = wait_for_grasp(self.motion.job, self.motion, self.config, {},
                                                  self.solver, 0, np.zeros(3), name)
                    else:
                        result = bowl_placement._confirm_recorded_palm(
                            self.motion, self.config, self.solver, 0, np.eye(4), .010,
                            "chasen_grasp_align", "茶筅", max_corrections=0)
                        stamp = result["observed_ns"]
                self.assertGreaterEqual(stamp - start, 600_000_000)
                self.assertLess(stamp - start, 700_000_000)
                self.assertFalse(self.commands)

    def test_motion_inside_tolerance_remains_interruptible(self):
        def moving():
            q = np.zeros(38)
            q[0] = .004 * (-1)**(self.now // 20_000_000)
            return q
        self.motion.stop.is_set.side_effect = lambda: self.now >= 1_500_000_000
        with self.assertRaises(InterruptedError):
            self.run_check(moving)

    def test_home_residual_produces_one_operator_notice_and_step_record(self):
        from kata import modules
        self.motion.job.update(run_id=str(uuid4()), step=1)
        start = self.now
        self.motion.last_receipt["sent_ns"] = start
        self.motion.feedback_sample = lambda: (np.full(38, .55), self.now)
        with (TemporaryDirectory() as tmp, patch.object(modules, "RUNS", Path(tmp)),
              patch.object(modules, "MODE", "live"), patch.object(kettle_return, "monotonic_ns", lambda: self.now),
              self.assertLogs(level="WARNING") as logs):
            folder = modules.step_dir(self.motion.job)
            folder.mkdir(parents=True)
            _, result = reference_ik.wait_for_joints(
                self.motion, self.config["execution"], np.zeros(38), "初期姿勢", seconds=.3)
            self.assertEqual(result["reason"], "stationary")
            self.assertTrue(result["warning"])
            self.assertGreater(result["observed_ns"] - start, 300_000_000)
            self.assertEqual(len(logs.records), 1)
            row = json.loads((folder / "convergence-warnings.jsonl").read_text())
            notice, = json.loads((folder.parent / "recovery-notices.json").read_text())
            self.assertEqual(notice["message"], row["message"])
            self.assertAlmostEqual(row["errors"][0]["error"], .55)

    def test_thumb_crosses_target_then_stops_short(self):
        start = self.now
        def sample():
            q = np.zeros(38)
            q[7] = min(.4, .04*((self.now-start)//20_000_000))
            return q, self.now
        self.motion.feedback_sample = sample
        with patch.object(kettle_return, "monotonic_ns", lambda: self.now), self.assertLogs(level="WARNING") as logs:
            measured, stamp = cup_fingers.wait_for_thumb(
                self.motion, self.config["execution"], [7], [.08], .06, "親指")
        self.assertAlmostEqual(measured[7], .4)
        self.assertGreaterEqual(stamp-start, 400_000_000)
        self.assertEqual(len(logs.records), 1)

    def test_invalid_feedback_never_passes_as_a_static_posture(self):
        from kata.detection import ObservationUnavailable
        self.motion.feedback_sample = lambda: (np.full(38, np.nan), self.now)
        with patch.object(kettle_return, "monotonic_ns", lambda: self.now), self.assertRaises(ObservationUnavailable):
            reference_ik.wait_for_joints(self.motion, self.config["execution"], np.zeros(38), "初期姿勢", seconds=.2)
