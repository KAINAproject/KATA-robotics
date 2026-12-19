import unittest

import numpy as np

from kata.grasp_recovery import micro_goal, steady_offset


class GraspRecoveryTest(unittest.TestCase):
    def test_only_small_stable_offsets(self):
        measured = np.zeros((3, 3))
        targets = measured + [.005, 0, 0]
        self.assertTrue(steady_offset(measured, targets))
        self.assertFalse(steady_offset(measured, targets * 3))
        targets[0, 0] += .002
        self.assertFalse(steady_offset(measured, targets))

    def test_command_limits_and_direction(self):
        current = np.zeros(38)
        def position(q):
            return q[:3] * .3
        target = np.array([.005, 0, 0])
        result = micro_goal(current, current, target, range(7), position)
        self.assertEqual(np.count_nonzero(result), 1)
        self.assertGreater(result[0], 0)
        self.assertLessEqual(result[0], np.radians(.5))
        self.assertLessEqual(np.linalg.norm(position(result)), .002)
        with self.assertRaises(ValueError):
            micro_goal(current, current + .01, target, range(7), position)
