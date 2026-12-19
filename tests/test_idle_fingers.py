from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from kata import taught
from kata.tasks import TaskCatalog


class IdleFingersTest(TestCase):
    def test_v31_only_curls_the_free_hand_between_handoffs(self):
        root = Path(__file__).resolve().parents[1]
        catalog = TaskCatalog(root / "library")
        config = catalog.profile_config("sadocompletev3.1", "sadocomplete")
        with patch.object(taught, "ROOT", root / "assets/sadocomplete"):
            plan = taught.trajectory(config)
            original = taught.trajectory(dict(config, idle_fingers=[]))
        q = plan["commands"]
        np.testing.assert_array_equal(plan["time_s"], original["time_s"])
        changed = np.zeros_like(q, dtype=bool)
        changed[0, 26:34] = True
        changed[:25, 7:15] = True
        changed[:25, 16:19] = True
        self.assertEqual(q[0, 18], original["commands"][0, 37])
        changed[0, 35:37] = True
        np.testing.assert_allclose(np.rad2deg(q[0, [16, 17, 35, 36]]), [90, 30, 90, 30])
        np.testing.assert_allclose(np.rad2deg(q[0, 7:15]), [45, 35, 32, 42, 28, 37, 25, 32])
        np.testing.assert_array_equal(q[0, 7:15], q[0, 26:34])
        np.testing.assert_allclose(q[:26, 26:34], np.tile(q[0, 26:34], (26, 1)))
        self.assertTrue(np.all(np.diff(q[:26, 7:15], axis=0) <= 0))
        for first, last, offset in [(0, 330, 26), (330, 1330, 7), (1330, 2420, 26), (2420, 2630, 7)]:
            changed[first+1:last, offset:offset+8] = True
            changed[first+1:last, offset+9:offset+12] = True
            self.assertAlmostEqual(q[(first+last)//2, offset+9], np.pi/2)
            self.assertAlmostEqual(q[(first+last)//2, offset+10], np.deg2rad(30))
            times = plan["time_s"][first:last+1]
            held = times <= times[-1] - 1.4
            if first:
                held &= times >= times[0] + 1.4
            self.assertTrue(held.any())
            np.testing.assert_allclose(q[first:last+1, offset+11][held], original["commands"][0, 37])
            fingers = q[first:last+1, offset:offset+8]
            np.testing.assert_allclose(np.rad2deg(fingers[len(fingers)//2]), [45, 35, 32, 42, 28, 37, 25, 32])
            dt = np.diff(plan["time_s"][first:last+1])
            self.assertLess((np.abs(np.diff(fingers, axis=0)) / dt[:, None]).max(), .9)
        np.testing.assert_array_equal(q[~changed], original["commands"][~changed])

        for source, offset in zip(config["recorded_sections"], (26, 7, 26, 7), strict=True):
            first, last = source["frame_pairs"][0][0], source["frame_pairs"][-1][0]
            dense, clock, knots = taught.recorded_playback(source, q, first, last)
            if first == 0:
                opening = dense[:knots[25]+1, 7:15]
                self.assertTrue(np.all(np.diff(opening, axis=0) <= 0))
            joints = [*range(offset, offset+8), offset+9, offset+10, offset+11]
            for joint in joints:
                expected = np.interp(clock, clock[knots], q[first:last+1, joint])
                np.testing.assert_allclose(dense[:, joint], expected, atol=1e-10)
