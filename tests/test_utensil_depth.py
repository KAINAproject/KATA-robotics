import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from policies.reference_replay.pick_place_vision import SAMPLE_STRIDE

from kata.detection import NoTarget
from kata.utensil_depth import localize_caddy, localize_held_whisk, localize_utensil, whisk_bowl_rim


class UtensilDepthTest(unittest.TestCase):
    def setUp(self):
        geometry = Path("/kata/library/utensil-grasp-d435.json")
        self.settings = json.loads(geometry.read_bytes())["planning"]
        self.x, self.y = np.meshgrid(np.arange(.28, .64, .0015), np.arange(-.24, .06, .0015))
        self.height = np.zeros_like(self.x)

    def cloth(self, cx, cy, width, length):
        within = (abs(self.x - cx) < width / 2) & (abs(self.y - cy) < length / 2)
        self.height[within] = .013 + .044 * ((self.x[within] - cx) / width + .5)
        return within

    def whisk(self, cx, cy):
        radius_squared = ((self.x - cx) / .025) ** 2 + ((self.y - cy) / .021) ** 2
        within = radius_squared < 1.
        self.height[within] = .102 - .046 * radius_squared[within]

    def locate(self, target, *, image_box=None, color=None):
        frame = {"calibration": {"recorded_depth_alignment": "color"}}
        if color is not None:
            frame.update(height=color.shape[0], width=color.shape[1], color_bgr=color)
        plane = {"normal": [0., 0., 1.], "plane_offset": .445}
        images = (self.x, self.y, self.height - .445, None, np.ones_like(self.height, dtype=bool),
                  self.height, plane)
        return localize_utensil(frame, np.eye(4), self.settings, target, images=images, image_box=image_box)

    def test_cloth_center_excludes_dark_depth_lookalike(self):
        self.cloth(.47, -.10, .061, .076)
        cloth = self.cloth(.36, -.15, .061, .076)
        intensity = np.repeat(np.repeat(cloth, SAMPLE_STRIDE, axis=0), SAMPLE_STRIDE, axis=1)
        color = np.repeat(intensity[:, :, None], 3, axis=2).astype(np.uint8) * 190
        center, _ = self.locate("chakin", color=color)
        np.testing.assert_allclose(center[:2], [.36, -.15], atol=.002)
        with self.assertRaises(NoTarget):
            self.locate("chakin", color=np.zeros_like(color))

    def test_thick_cloth_needs_enough_measured_surface(self):
        cloth = self.cloth(.36, -.15, .061, .076)
        self.cloth(.47, -.10, .036, .054)
        center, quality = self.locate("chakin")
        np.testing.assert_allclose(center, [.36, -.15, -.410], atol=.002)
        self.assertGreater(quality["bounds"][1][2] - quality["bounds"][0][2], .040)
        self.height[cloth] = 0.
        with self.assertRaises(NoTarget):
            self.locate("chakin")

    def test_caddy_matches_rotated_lid_and_rejects_missing_depth(self):
        directory = Path("/kata/library/references/sadocomplete-caddy")
        rule = json.loads((directory / "manifest.json").read_bytes())
        templates = [cv2.imread(str(directory / item["file"]), 0) for item in rule["templates"]]
        height, width = templates[0].shape
        gray = np.full((260, 380), 175, np.uint8)
        u, v = 190, 120
        cv2.ellipse(gray, (u, v + 8), (46, 42), 0, 0, 360, 25, -1)
        # A half turn reverses the leaf and avoids sharing the detector's rotation implementation.
        gray[v-height//2:v+height//2+1, u-width//2:u+width//2+1] = templates[0][::-1, ::-1]
        _, jpg = cv2.imencode(".png", gray)
        frame = dict(color=jpg, height=len(gray), width=gray.shape[1], calibration={"recorded_depth_alignment":"color"})
        yy, xx = np.indices(gray[::2, ::2].shape) * 2
        above = np.where((xx-u)**2 + (yy-v-8)**2 < 45**2, .067, 0.)
        z = above-.44
        images = xx/1000, yy/1000, z, None, np.ones_like(z, bool), above, {}
        with patch("kata.utensil_depth.depth_height_image", return_value=images):
            xyz, quality = localize_caddy(frame, np.eye(4), {}, rule, templates)
            np.testing.assert_allclose(xyz, [u/1000, v/1000, -.373], atol=.002)
            np.testing.assert_allclose(quality["lid_pixel"], [u,v], atol=1)
            above[:] = 0.
            with self.assertRaises(NoTarget):
                localize_caddy(frame, np.eye(4), {}, rule, templates)

    def test_whisk_footprint_excludes_depth_joined_to_its_base(self):
        self.whisk(.49, -.02)
        clean, quality = self.locate("chasen")
        self.assertLess(quality["bounds"][1][2] - quality["bounds"][0][2], .048)
        attached = (.511 < self.x) & (self.x < .551) & (abs(self.y + .02) < .003)
        self.height[attached] = .058
        center, quality = self.locate("chasen")
        np.testing.assert_allclose(center, clean, atol=.003)
        self.assertLess(quality["bounds"][1][0], .520)

    def test_whisk_requires_a_unique_candidate(self):
        self.whisk(.43, -.05)
        self.whisk(.53, -.05)
        with self.assertRaisesRegex(NoTarget, "found 2"):
            self.locate("chasen")

    def test_held_whisk_identifies_the_wide_end_and_rejects_an_ambiguous_axis(self):
        length, cross = np.meshgrid(np.linspace(-.055, .055, 81), np.linspace(-.5, .5, 31))
        for sign in (-1, 0, 1):
            with self.subTest(sign=sign):
                width = .021 + .022 * np.clip(sign * length / .04, 0., 1.)
                xyz = np.stack([length, cross * width, -.24 + .003 * cross**2], axis=-1)
                hsv = np.broadcast_to([20, 150, 160], xyz.shape)
                pixels = (xyz, hsv, None, np.full(length.shape, .15), None)
                with patch("kata.utensil_depth.tabletop_pixels", return_value=pixels):
                    if sign == 0:
                        with self.assertRaisesRegex(NoTarget, "穂先と柄"):
                            localize_held_whisk({}, np.eye(4), {}, [-.025, 0., -.24])
                    else:
                        center, quality = localize_held_whisk({}, np.eye(4), {}, [-.025, 0., -.24])
                        tip = np.array(quality["bristle_tip_xyz_m"])
                        self.assertGreater(sign * (tip[0] - center[0]), .045)
                        self.assertGreater(sign * quality["axis_xyz"][0], .99)

    def test_whisk_checks_the_height_of_the_bristles_above_the_table(self):
        self.whisk(.49, -.02)
        self.height[self.height > 0] += .060
        with self.assertRaises(NoTarget):
            self.locate("chasen")

    def test_plastic_whisk_depth_spans_the_occluded_grip(self):
        length, cross = np.meshgrid(np.linspace(-.06, .06, 101), np.linspace(-.5, .5, 41))
        width = .022 + .034 * np.clip(length / .035, 0., 1.)
        angle = np.pi * cross
        xyz = np.stack([length, .5 * width * np.sin(angle), -.31 + .5 * width * np.cos(angle)], axis=-1)
        hsv = np.broadcast_to([18, 55, 140], xyz.shape).copy()
        hsv[np.abs(length) < .008] = 0
        pixels = (xyz, hsv, None, np.full(length.shape, .13), None)
        with patch("kata.utensil_depth.tabletop_pixels", return_value=pixels):
            _, shot = localize_held_whisk({}, None, {}, [-.08, -.025, -.30], plastic=True)
            self.assertGreater(shot["bristle_tip_xyz_m"][0], .05)
            hsv[length < 0.] = 0
            with self.assertRaises(NoTarget):
                localize_held_whisk({}, None, {}, [-.08, -.025, -.30], plastic=True)

    def test_occupied_bowl_needs_an_arc_around_the_opening(self):
        phi, height = np.meshgrid(np.linspace(-2.5, 2.5, 150), np.linspace(-.363, -.357, 9))
        xyz = np.stack([.27 + .056*np.cos(phi), .041 + .056*np.sin(phi), height], axis=-1)
        hsv = np.zeros(xyz.shape)
        cup = dict(bounds=[[.23, -.01, -.42], [.33, .11, -.36]], center=[.28, .05, -.39])
        with patch("kata.utensil_depth.tabletop_pixels", return_value=(xyz, hsv, None, None, None)):
            args = ({}, None, {"cup_diameter_m": [.085, .163]}, cup)
            rim = whisk_bowl_rim(*args)
            np.testing.assert_allclose(rim["xyz_m"], [.27, .041, -.36], atol=1e-6)
            self.assertAlmostEqual(rim["radius_m"], .056, places=6)
            settings = json.loads(Path("/kata/library/cup-grasp-d435.json").read_text())["planning"]
            hsv[..., 2] = 230
            args = ({}, None, settings, cup)
            self.assertAlmostEqual(whisk_bowl_rim(*args)["radius_m"], .056, places=6)
            hsv[np.abs(phi) > .8, 2] = 255
            with self.assertRaises(NoTarget):
                whisk_bowl_rim(*args)

    def test_qwen_center_can_select_a_partial_folded_cloth(self):
        partial = self.cloth(.37, -.15, .024, .031)
        rows, cols = np.nonzero(partial)
        box = SAMPLE_STRIDE * np.array([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
        self.cloth(.47, -.10, .061, .076)
        center, _ = self.locate("chakin")
        np.testing.assert_allclose(center[:2], [.47, -.10], atol=.002)

        center, _ = self.locate("chakin", image_box=box)
        np.testing.assert_allclose(center, [.37, -.15, -.410], atol=.002)
        self.height[partial] = .012
        with self.assertRaises(NoTarget):
            self.locate("chakin", image_box=box)

    def test_qwen_center_keeps_the_full_surface_when_the_shape_matches(self):
        full = self.cloth(.37, -.15, .061, .076)
        rows, cols = np.nonzero(full & (self.height > .040))
        box = SAMPLE_STRIDE * np.array([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
        reference, _ = self.locate("chakin")
        center, _ = self.locate("chakin", image_box=box)
        np.testing.assert_array_equal(center, reference)
