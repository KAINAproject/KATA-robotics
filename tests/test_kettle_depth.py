import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from kata.detection import NoTarget
from policies.reference_replay import pick_place_vision as vision


class KettleDepthTest(unittest.TestCase):
    def locate(self, shells, *, joined_clutter=False, surrounding_clutter=False):
        settings = json.loads(Path('/kata/library/kettle-grasp-d435.json').read_bytes())['planning']
        # Orthographic, calibrated depth views of a convex body and a concave open bowl.
        # No handle, lid, spout or RGB data are present in any fixture.
        x, y = np.meshgrid(np.linspace(.37,.68,310),np.linspace(.045,.425,380))
        z = np.full_like(x,-.445)
        rx, ry, rz = settings['body_radii_m']
        for (cx,cy,cz), sign in shells:
            disc = 1 - ((x-cx)/rx)**2 - ((y-cy)/ry)**2
            mask = disc >= 0
            z[mask] = cz + sign*rz*np.sqrt(disc[mask])
            if surrounding_clutter:
                z[(disc < 0) & (disc >= -1.2)] = cz + .046
        if joined_clutter:
            # A thin strip of depth joins a large raised surface to the kettle silhouette.
            z[(x > .548) & (x < .642) & (y > .073) & (y < .235)] = -.36
            z[(x > .521) & (x < .553) & (abs(y-.15) < .004)] = -.36
        mount = np.eye(4)
        mount[:3,3] = [.50,.22,.3]
        images = (x,y,z,np.ones_like(x),np.ones_like(x,bool),z+.445,
                  {'normal':[0.,0.,1.], 'plane_offset':.445})
        with patch.object(vision,'depth_height_image',return_value=images):
            return vision.localize_depth_kettle({'calibration':{'recorded_depth_alignment':'color'}},mount,settings)

    def test_measures_translated_body_and_rejects_bowl_in_same_workspace(self):
        for center in ([.52,.15,-.355],[.57,.21,-.345]):
            xyz, quality = self.locate([(center,1),([.442,.336,-.355],-1)])
            np.testing.assert_allclose(xyz,center,atol=.001)
            self.assertGreater(quality['front_surface_fraction'],.85)

    def test_ambiguous_or_absent_body_fails_before_approach(self):
        for shells in ([], [([.5,.22,-.35],-1)], [([.45,.14,-.355],1),([.58,.30,-.355],1)]):
            with self.assertRaises(NoTarget):
                self.locate(shells)

    def test_separates_body_from_an_adjacent_depth_region(self):
        center = [.47, .15, -.355]
        xyz, _ = self.locate([(center, 1)], joined_clutter=True)
        np.testing.assert_allclose(xyz, center, atol=.001)
        with self.assertRaises(NoTarget):
            self.locate([], joined_clutter=True)

    def test_scores_the_body_inside_its_projected_silhouette(self):
        center = [.50, .22, -.355]
        xyz, _ = self.locate([(center, 1)], surrounding_clutter=True)
        np.testing.assert_allclose(xyz, center, atol=.002)

    def test_refines_noisy_tabletop_without_accepting_a_steep_plane(self):
        x, y = np.meshgrid(np.linspace(.18, .68, 640), np.linspace(-.44, .48, 480))
        rng = np.random.default_rng(42)
        noise = rng.normal(0, .0018, x.shape)
        raised = .012 * (rng.random(x.shape) < .28)
        workspace = np.ones(x.shape, dtype=bool)
        z = -.442 + .009*(x-.43) + .005*y + noise + raised
        plane = vision.depth_table_plane(x, y, z, workspace)
        np.testing.assert_allclose(plane['normal'], [-.009, -.005, 1.], atol=.001)
        self.assertLess(plane['plane_rms_mm'], 2.5)
        with self.assertRaises(NoTarget):
            vision.depth_table_plane(x, y, -.442 + .085*(x-.43), workspace)
