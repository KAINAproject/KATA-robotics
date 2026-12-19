from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from kata.live_tool_observations import LiveToolObservations


class ContinuousDepthTest(unittest.TestCase):
    def setUp(self):
        with patch("kata.live_tool_observations.Thread.start"):
            self.worker = LiveToolObservations(shm=Path("/unused"))
        self.config = dict(ee_frame="robot", cameras=dict(d435="kaina_d435_frames", max_age_ms=400))
        self.stop = Event()
        self.slot = SimpleNamespace(key=(7, 12), calibration={})
        self.enterContext(patch("kata.live_tool_observations.latest_rgbd_slot", return_value=nullcontext(self.slot)))
        self.enterContext(patch("kata.live_tool_observations.time.monotonic_ns", return_value=1_000_000_000))
        self.meta = dict(session_id=7, sequence=11, monotonic_ns=900_000_000, timestamp_ns=1234)
        self.quality = dict(table_plane=dict(normal=[0, 0, 1]), tray_center_xyz_m=[.3, 0., -.43])
        self.xyz = np.array([.42, .05, -.37])
        self.fits = {"caddy": (self.xyz, self.quality)}
        self.worker.latest = self.meta, self.fits, SimpleNamespace(frame="robot", kensui={})
        # Do not wait for a new sample in the negative cases.
        self.worker.done.set()

    def read(self, after=0, name="caddy"):
        return self.worker.measurement(name, self.config, after, self.stop)

    def test_original_capture_metadata_and_independent_measurements(self):
        for name in ("right-cup", "left-cup", "chakin", "chasen", "kettle", "caddy", "kensui"):
            self.config["kensui_grasp"] = dict(d435={})
            self.fits[name] = self.xyz, self.quality
            meta, (xyz, quality) = self.read(name=name)
            self.assertEqual(meta, self.meta)
            self.assertTrue(quality["continuous_depth"])
            np.testing.assert_equal(xyz, self.xyz)
            xyz[0] = 0
            quality["table_plane"]["normal"][2] = 0
            self.assertEqual(self.xyz[0], .42)
            self.assertEqual(self.quality["table_plane"]["normal"][2], 1)

    def test_expired_before_motion_wrong_session_or_camera(self):
        self.assertIsNone(self.read(after=self.meta["monotonic_ns"]))
        self.meta["monotonic_ns"] = 599_999_999
        self.assertIsNone(self.read())
        self.meta["monotonic_ns"] = 900_000_000
        self.slot.key = (8, 20)
        self.assertIsNone(self.read())
        self.slot.key = (7, 10)
        self.assertIsNone(self.read())
        self.slot.key = (7, 12)
        self.slot.calibration["kata_replay"] = True
        self.assertIsNone(self.read())
        self.stop.set()
        with self.assertRaises(InterruptedError):
            self.read()

    def test_no_substitution_for_missing_landmark(self):
        self.assertIsNone(self.read(name="chasen"))
        self.config["caddy_arm_reference"] = dict(tray_centerline=True)
        self.assertIsNotNone(self.read())
        del self.quality["tray_center_xyz_m"]
        self.assertIsNone(self.read())
        self.config["caddy_arm_reference"] = {}
        self.xyz[1] = np.nan
        self.assertIsNone(self.read())
