from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np


@unittest.skipUnless(Path("/kata/kata/perception.py").is_file(), "requires perception container")
class CloudRetryTest(unittest.TestCase):
    def test_body_center_includes_handle_and_tracking_stays_local(self):
        from kata.detection import RunSignal
        from kata.perception import Perception

        def capture(after, **kwargs):
            return dict(monotonic_ns=after+1, timestamp_ns=1, sequence=1, session_id=7)

        for name in ("kettle", "chasen", "chakin", "caddy", "left-cup", "right-cup"):
            for first in (True, False):
                with self.subTest(name=name, first=first):
                    args = dict(after_ns=0, session_id=7, center=[.5, .25, -.4])
                    if first:
                        args["initial_cloud"] = True
                    job = dict(operation=name+"-cloud", args=args)
                    config = {name.replace("-", "_")+"_dp3": True}
                    with patch("kata.chasen_dp3.sphere", return_value=np.empty((0, 3))) as sphere:
                        Perception.object_cloud(job, config, name, "left", capture, None, None, RunSignal())
                    self.assertEqual(sphere.call_args.args[3], .24 if first and name == "kettle" else .1)

    def test_missing_depth_uses_new_frame(self):
        from kata.detection import NoTarget, RunSignal
        from kata.perception import Perception

        def capture(after, **kwargs):
            return dict(monotonic_ns=after+1, timestamp_ns=1, sequence=1, session_id="camera")

        locate = Mock(side_effect=[NoTarget("missing"), (np.ones(3), {})])
        job = dict(operation="chasen-cloud", args=dict(after_ns=0), run_id="test")
        with patch("kata.perception.publish_grasp"), patch("kata.chasen_dp3.sphere", return_value=np.ones((1, 3))):
            result = Perception.object_cloud(job, dict(chasen_dp3=True, ee_frame="ee"), "chasen", "right",
                                             capture, locate, None, RunSignal())
        self.assertEqual(result["monotonic_ns"], locate.call_args_list[0].args[0]["monotonic_ns"] + 1)


@unittest.skipUnless(Path("/kata/kata/trajectory/kettle_carry.py").is_file(), "requires reference-ik container")
class HeightRetryTest(unittest.TestCase):
    def test_one_extra_window_without_motion(self):
        from kata.trajectory import kettle_carry as carry
        from kata.detection import ObservationUnavailable

        motion = Mock(last_receipt=dict(sent_ns=1))
        solver = Mock()
        solver.forward.return_value = np.ones((2, 4, 4))
        config = dict(grasp_control={}, execution=dict(command_hz=50))
        with patch.object(carry, "GraspConvergence"), patch.object(carry, "fresh_feedback") as samples:
            samples.side_effect = [[], [(None, 2)], [], []]
            self.assertEqual(carry.height_sample(motion, config, solver), (1., 2))
            with self.assertRaises(ObservationUnavailable):
                carry.height_sample(motion, config, solver)
        self.assertEqual(samples.call_count, 4)
        motion.segment.assert_not_called()
