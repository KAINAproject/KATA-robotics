import unittest
from pathlib import Path

import cv2
import numpy as np

from kata.tool_tracking import TabletopDetector, caddy_tray_center


class RoundTrayTest(unittest.TestCase):
    def setUp(self):
        self.detector = TabletopDetector(Path(__file__).resolve().parents[1] / "library/operator-tools")
        self.image = np.full((90, 160, 3), 180, np.uint8)
        y, x = np.indices(self.image.shape[:2])
        self.xyz = np.stack([(x-80)*.006, (y-45)*.006, x*0], axis=2)

    def detect(self):
        return self.detector.detect(self.image, self.xyz, np.eye(4)).get("round_tray")

    def test_cropped_tray_with_utensil_and_missing_depth(self):
        cv2.circle(self.image, (92, 68), 30, (20,)*3, -1)
        self.image[42:55, 93:105] = 210
        self.xyz[60:70, 70:100] = np.nan
        np.testing.assert_allclose(self.detect(), [.072, .138, .005], atol=.006)
        self.xyz[:] = np.nan
        self.assertIsNone(self.detect())

    def test_caddy_projected_rim_without_tray_depth(self):
        mount = np.eye(4)
        mount[2, 3] = 1.01
        plane = dict(normal=[0., 0., 1.], plane_offset=0.)
        rays = self.xyz.copy()
        rays[..., 2] = -1.
        def detect():
            return caddy_tray_center(self.image, rays, mount, plane, [.36, .36, .01])
        self.assertIsNone(detect())
        cv2.circle(self.image, (92, 68), 30, (20,)*3, -1)
        np.testing.assert_allclose(detect(), [.072, .138, .01], atol=.006)

    def test_projected_rim_with_connected_finger(self):
        image = np.full((360, 640, 3), 180, np.uint8)
        cv2.circle(image, (320, 230), 120, (20,)*3, -1)
        cv2.rectangle(image, (430, 210), (530, 230), (20,)*3, -1)
        y, x = np.indices(image.shape[:2])
        rays = np.stack([(x-320)*.0015, (y-230)*.0015, np.full_like(x, -1)], axis=2)
        mount = np.eye(4)
        mount[2, 3] = 1.01
        plane = dict(normal=[0., 0., 1.], plane_offset=0.)
        center = caddy_tray_center(image, rays, mount, plane, [.36, .36, .01])
        np.testing.assert_allclose(center, [0., 0., .01], atol=.003)

    def test_small_bowl_and_square_mat(self):
        cv2.circle(self.image, (23, 40), 14, (20,)*3, -1)
        self.image[15:75, 60:120] = 20
        self.assertIsNone(self.detect())
