from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kata.detection import NoTarget
from kata.live_caddy import LiveCaddy


class LiveCaddyTest(unittest.TestCase):
    def setUp(self):
        model = Mock(size=np.array([.052, .062, .058]))
        model.fit.side_effect = lambda pts, center, table: dict(
            position_m=center.tolist(), orientation_xyzw=[0., 0., 0., 1.], fit_rmse_m=.0025)
        self.detector = LiveCaddy(Path("/kata/library"), model, np.eye(4))
        self.y, self.x = np.indices((100, 240)) * .001
        self.z = np.zeros_like(self.x)
        self.grid = self.x, self.y, self.z, None, np.ones_like(self.z, bool), self.z, {}
        self.color = np.zeros((200, 480, 3), np.uint8)

    def disc(self, x, radius=.028, height=.070):
        self.z[(self.x - x)**2 + (self.y - .05)**2 < radius**2] = height

    @patch("kata.live_caddy.match_caddy_lid")
    def test_empty_scene_hollow_rim_and_tall_whisk_skip_rgb(self, match):
        self.assertIsNone(self.detector.locate(self.grid, self.color, None))
        self.disc(.05)
        self.disc(.05, .022, 0.)
        self.disc(.17)
        self.disc(.17, .014, .120)
        self.assertIsNone(self.detector.locate(self.grid, self.color, None))
        self.disc(.05)
        fit = self.detector.locate(self.grid, self.color, None)
        np.testing.assert_allclose(fit["position_m"], [.05, .05, .041], atol=.001)
        match.assert_not_called()
        self.assertNotIn("templates", vars(self.detector))

    @patch("kata.live_caddy.match_caddy_lid")
    def test_competing_clouds_must_agree_with_one_lid(self, match):
        self.disc(.05)
        self.disc(.17)
        match.return_value = np.array([.17, .05, .07]), {"match_score": .94}, None
        fit = self.detector.locate(self.grid, self.color, None)
        self.assertAlmostEqual(fit["position_m"][0], .17, places=3)
        self.assertEqual(fit["lid_match_score"], .94)
        match.assert_called_once()
        match.return_value = np.array([.11, .05, .07]), {"match_score": .95}, None
        with self.assertRaises(NoTarget):
            self.detector.locate(self.grid, self.color, None)

    @patch("kata.live_caddy.match_caddy_lid", side_effect=NoTarget("unconfirmed"))
    def test_whisk_conflict_or_weak_fit_requires_confirmation(self, match):
        self.disc(.05)
        with self.assertRaises(NoTarget):
            self.detector.locate(self.grid, self.color, np.array([.051, .05, .1]))
        self.detector.model.fit.side_effect = None
        self.detector.model.fit.return_value = dict(orientation_xyzw=[0., 0., 0., 1.], fit_rmse_m=.004)
        with self.assertRaises(NoTarget):
            self.detector.locate(self.grid, self.color, None)
        self.assertEqual(match.call_count, 2)
