import unittest
from math import radians
import numpy as np
from kata.forearm_integral import ArmIntegral


class ForearmTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(gain_per_s=.4, limit_deg=2, rate_deg_s=.5)
        self.trim = ArmIntegral(self.cfg, {})
        self.goal = np.zeros(38)
        self.actual = np.full(38, radians(-4))

    def test_both_arms_only_and_saturation(self):
        sent = None
        for i in range(501):
            sent = self.trim.apply(self.goal, self.actual, i*10_000_000, sent)
        self.assertEqual(np.flatnonzero(sent).tolist(), list(range(7))+list(range(19,26)))
        np.testing.assert_allclose(sent[self.trim.indices], radians(2))
        np.testing.assert_array_equal(self.goal, np.zeros(38))

    def test_duplicate_motion_large_gap_and_pause(self):
        for t in [0, 10, 10, 5, 500]:
            sent = self.trim.apply(self.goal, self.actual, t*1_000_000, self.goal)
        np.testing.assert_allclose(sent[self.trim.indices], radians(.005))
        self.goal[0] = .05
        self.actual[1] += .02
        self.actual[2] = -.2
        self.actual[3] = -.001
        for t in [510, 520]:
            sent = self.trim.apply(self.goal, self.actual, t*1_000_000, sent)
            if t == 510:
                np.testing.assert_allclose((sent-self.goal)[:4], radians(.005))
        np.testing.assert_allclose((sent-self.goal)[:4], radians(.005))
        self.assertAlmostEqual(sent[4], radians(.015))

    def test_override_and_joint_limit(self):
        cfg = dict(self.cfg, joints={"left_elbow": {"gain_per_s": 0}})
        trim = ArmIntegral(cfg, {"right_elbow": (-1., .0001)})
        sent = None
        for i in range(50):
            sent = trim.apply(self.goal, self.actual, i*10_000_000, sent)
        self.assertEqual(sent[22], 0.)
        self.assertEqual(sent[3], .0001)
        self.goal[3] = -.1
        self.assertAlmostEqual(trim.apply(self.goal, self.actual, 500_000_000, sent)[3], -.0999)
        for bad in [float("nan"), -1., 1.1]:
            with self.assertRaises(ValueError):
                ArmIntegral(dict(cfg, gain_per_s=bad), {})

    def test_stream_holds_nominal_and_checks_actual_send_speed(self):
        from time import monotonic, monotonic_ns
        from unittest.mock import Mock
        from kata.commands import CommandStream
        adapter = Mock()
        adapter.publish_action.return_value = {"published": True}
        settings = dict(max_lag_seconds=.5, feedback_stale_seconds=.5,
                        command_hz=50, max_speed_rad_s=None)
        stream = CommandStream(adapter, settings, check_tracking=False, integral=self.trim)
        now = monotonic_ns()
        for i in range(11):
            adapter.latest_joint_state.return_value = dict(joint_positions=self.actual,
                joint_state_received_monotonic_ns=now-(11-i)*10_000_000)
            stream.send(self.goal if i == 0 else stream.nominal, monotonic())
        self.assertAlmostEqual(stream.previous[3], radians(.05))
        np.testing.assert_array_equal(stream.nominal, self.goal)
        np.testing.assert_array_equal(adapter.publish_action.call_args.args[0], stream.previous)
        adapter.latest_joint_state.return_value["joint_state_received_monotonic_ns"] = now
        with self.assertRaisesRegex(RuntimeError, "speed"):
            stream.send(self.goal, monotonic(), speed=.0001)
        self.assertEqual(adapter.publish_action.call_count, 11)

    def test_static_tracking_gap_warns_once_and_keeps_publishing(self):
        from time import monotonic, monotonic_ns
        from unittest.mock import Mock
        from kata.commands import CommandStream
        adapter = Mock()
        adapter.publish_action.return_value = {"published": True}
        settings = dict(max_lag_seconds=.5, feedback_stale_seconds=.5, tracking_error_rad=.35,
                        command_hz=50, max_speed_rad_s=1.)
        stream = CommandStream(adapter, settings)
        stream.previous = np.zeros(38)
        stream.previous[4] = .6
        with self.assertLogs(level="WARNING") as logs:
            for _ in range(3):
                adapter.latest_joint_state.return_value = dict(
                    joint_positions=[0.]*38, joint_state_received_monotonic_ns=monotonic_ns())
                stream.send(stream.previous.copy(), monotonic())
        self.assertEqual(len(logs.records), 1)
        self.assertIn("関節追従誤差", logs.output[0])
        self.assertEqual(adapter.publish_action.call_count, 3)

    def test_guard_rejects_jump_and_accumulated_release(self):
        from types import SimpleNamespace
        from kata.forearm_integral import ForearmGuard
        for sequence in ([0, 1.5], [0, .6, 1.2, 1.8]):
            stream = SimpleNamespace()
            guard = ForearmGuard(stream)
            with self.assertRaisesRegex(RuntimeError, '急変'):
                for i, angle in enumerate(sequence):
                    stream.last_check = (i*10_000_000, None, [0.]*7, None)
                    guard([radians(angle)]*7)

    def test_jump_blocks_publish(self):
        from time import monotonic, monotonic_ns
        from unittest.mock import Mock
        from kata.commands import CommandStream
        from kata.forearm_integral import ForearmGuard
        adapter = Mock()
        adapter.publish_action.return_value = {"published": True}
        settings = dict(max_lag_seconds=.5, feedback_stale_seconds=.5,
                        command_hz=50, max_speed_rad_s=1.)
        stream = CommandStream(adapter, settings, check_tracking=False)
        guard = ForearmGuard(stream)
        arm = [0.]*38
        now = monotonic_ns()
        adapter.latest_joint_state.return_value = dict(joint_positions=arm,
            joint_state_received_monotonic_ns=now-10_000_000)
        stream.send(arm, monotonic(), measured_guard=guard)
        # A large static tracking gap alone must not block publication.
        stream.previous[4] = radians(7.61)
        stream.send(stream.previous.copy(), monotonic(), measured_guard=guard)
        self.assertEqual(adapter.publish_action.call_count, 2)
        moved = arm.copy()
        moved[4] = radians(2)
        adapter.latest_joint_state.return_value = dict(joint_positions=moved,
            joint_state_received_monotonic_ns=now)
        with self.assertRaisesRegex(RuntimeError, '急変'):
            stream.send(arm, monotonic(), measured_guard=guard)
        self.assertEqual(adapter.publish_action.call_count, 2)

    def test_left_guard_ignores_right_axis(self):
        from types import SimpleNamespace
        from kata.forearm_integral import FOREARM, ForearmGuard
        from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
        self.assertEqual(len(FOREARM), 6)
        for label, index in FOREARM.items():
            side = 'left' if label in ('left-cup_dp3','kettle_dp3') else 'right'
            self.assertEqual(KAINA_COMMAND_NAMES[index], side+'_forearm')
        stream = SimpleNamespace(last_check=(1, None, [0.]*38, None))
        guard = ForearmGuard(stream, 23)
        q = [0.]*38
        q[4] = 1.
        guard(q)
        stream.last_check = (10_000_001, None, [0.]*38, None)
        q[23] = .2
        with self.assertRaisesRegex(RuntimeError, '左前腕'):
            guard(q)


class SessionTest(unittest.TestCase):
    def test_segments_repeat_hold_and_receipts(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from time import sleep, monotonic
        from unittest.mock import patch
        from uuid import uuid4
        from kata import robot_io as io

        class LaggingArm(io.RecordedTransport):
            def publish_action(self, joints):
                self.joints = joints.copy()
                self.joints[3] += radians(3)
                return {"published": True}

        profile = Path("/kata/library/profiles/sadocomplete.json")
        with (TemporaryDirectory() as tmp, patch.object(io, "MODE", "live"),
              patch.object(io, "run_dir", return_value=Path(tmp)),
              patch.object(io, "profile_path", return_value=profile),
              patch.object(io, "alive", return_value=True),
              patch("kaina_policy.integrations.zenoh.Ros2CdrZenohAdapter",
                    return_value=LaggingArm([0.]*38))):
            session = io.MotionSession(dict(run_id=str(uuid4())))
            try:
                self.assertTrue(session.ready.wait(2))
                for step in (1, 2):
                    job = dict(segment_id=str(uuid4()), step=step, label=f"segment-{step}",
                               times=[0., .1], commands=[[0.]*38]*2)
                    session.submit(job)
                    deadline = monotonic()+2
                    while not (receipt := session.segment_state(job))["done"]:
                        self.assertLess(monotonic(), deadline)
                    self.assertEqual(receipt["command"], [0.]*38)
                    sleep(.2)
            finally:
                report = session.close()
            self.assertIsNone(report["fault"])
            rows = [json.loads(row) for row in (Path(tmp)/"robot-io.jsonl").read_text().splitlines()]
            self.assertTrue({"repeat", "hold", "segment-1", "segment-2"} <= {r["phase"] for r in rows})
            self.assertTrue(all(r["nominal"] == [0.]*38 for r in rows))
            elbow = np.array([r["command"][3] for r in rows])
            self.assertTrue(np.all(np.diff(elbow) <= 0))
            self.assertLess(elbow[-1], 0)
            elapsed = (int(rows[-1]["measured_ns"])-int(rows[0]["measured_ns"]))*1e-9
            self.assertLessEqual(abs(elbow[-1]), radians(1)*elapsed + 1e-10)
