import unittest
from unittest.mock import Mock, patch

import numpy as np

from kata.detection import ObservationUnavailable
from kata.motion_client import RemoteMotion
from kata.trajectory import kensui_pour


class PourHeightTest(unittest.TestCase):
    def measure(self, delay=2390, age=5, moving=False, gap=False, sent=0):
        now = 0
        motion = RemoteMotion(Mock(), Mock(failure=None))
        motion.stop.is_set.return_value = False
        motion.last_receipt = {"sent_ns": sent * 10**6}
        solver = Mock()

        def forward(q):
            poses = np.zeros((2, 4, 4))
            poses[1, 2, 3] = q[0]
            return poses

        def ask(name, history):
            nonlocal now
            self.assertEqual(name, "read-joints")
            self.assertTrue(history)
            now += delay * 10**6
            stamp = now - age * 10**6
            samples = [(stamp - i * 10**6, [.1]*38) for i in range(240, 0, -20)
                       if not gap or i not in (100, 120, 140)]
            return dict(history=samples, stamp=stamp, joints=[.12 if moving else .1]*38)

        motion.job.ask.side_effect = ask
        solver.forward.side_effect = forward
        config = dict(execution=dict(settle_seconds=1, feedback_stale_seconds=.3, command_hz=50),
                      grasp_control=dict(prediction_translation_m=.01, settled_spread_m=.005, settled_seconds=.2))
        with patch.object(kensui_pour, "monotonic_ns", lambda: now):
            return kensui_pour.height_sample(motion, config, solver, settle=True)

    def test_fresh_window_after_delayed_read(self):
        self.assertEqual(self.measure(), (.1, 2385000000))
        self.assertEqual(self.measure(delay=250), (.1, 245000000))

    def test_reject_expired_moving_discontinuous_or_precommand_samples(self):
        for args in (dict(age=301), dict(moving=True), dict(gap=True), dict(sent=2300), dict(delay=4100)):
            with self.subTest(args=args), self.assertRaises(ObservationUnavailable):
                self.measure(**args)
