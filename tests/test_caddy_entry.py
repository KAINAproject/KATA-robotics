import unittest

import numpy as np

from kata.trajectory.chasen_live import smooth_caddy_entry


class CaddyEntryTest(unittest.TestCase):
    def test_held_arm_joins_moving_recording_without_changing_fingers_or_tail(self):
        t = np.arange(151) / 50
        path = np.tile(t[:, None], (1, 38))
        path[:, :7] = 0.
        path[:, 0] = .3 * np.minimum(t / .4, 1.) - .2 * t
        original = path.copy()
        rows = smooth_caddy_entry(path, t + 3.)
        np.testing.assert_array_equal(path, original)
        np.testing.assert_array_equal(rows[0], path[0])
        np.testing.assert_array_equal(rows[:, 7:], path[:, 7:])
        np.testing.assert_array_equal(rows[100:], path[100:])
        self.assertLess(rows[:, 0].max(), path[:, 0].max() / 4)
        self.assertLess(abs(rows[1, 0]), 1e-6)
        self.assertAlmostEqual(rows[100, 0] - rows[99, 0], -.004, places=5)

    def test_carry_rejects_elbow_extension_even_between_safe_endpoints(self):
        from kata.detection import GraspNotConverged
        from kata.trajectory.taught_replay import check_caddy_elbow

        rows = np.zeros((3, 38))
        rows[:, 3] = np.deg2rad([-4., 0., -1.])
        check_caddy_elbow(rows)
        rows[1, 3] = np.deg2rad(45.87)
        with self.assertRaisesRegex(GraspNotConverged, "右肘"):
            check_caddy_elbow(rows)
