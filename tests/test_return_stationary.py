import unittest
import numpy as np
from kata.trajectory.reference_ik import return_stationary


class ReturnStationaryTest(unittest.TestCase):
    def setUp(self):
        self.settings = dict(command_hz=50, settle_seconds=1, home_tolerance_rad=.15,
                             return_stationary_spread_rad=.01)
        self.samples = []
        self.q = np.zeros(38)
        self.q[7] = .91

    def check(self, tick):
        return return_stationary(self.samples, tick*20_000_000, self.q, np.zeros(38), self.settings)

    def test_stable_finger_offset(self):
        for i in range(50):
            self.assertFalse(self.check(i))
        self.assertTrue(self.check(50))

    def test_arm_outside_tolerance(self):
        for joint in (0, 25):
            self.samples.clear()
            self.q[joint] = .16
            for i in range(50):
                self.assertFalse(self.check(i))
            self.assertTrue(self.check(50))
            self.q[joint] = 0.

    def test_motion_and_feedback_gap(self):
        for i in range(60):
            self.q[16] += .001
            self.assertFalse(self.check(i))
        self.assertFalse(self.check(59))
        self.assertFalse(self.check(120))
        self.assertFalse(self.check(121))
