"""Verify native lens projection, the deployed decoder and independent teaching landmarks."""

import json
from pathlib import Path
import unittest

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from simulation.wrist_camera import GL_TO_OPTICAL, WristCamera, camera_orientations


ROOT = Path("/kata/simulation")
FIXTURES = Path(__file__).with_name("fixtures")


class WristProjectionTest(unittest.TestCase):
    def test_rendered_markers(self):
        mount = {"quat_wxyz": [1, 0, 0, 0]}
        directions = np.array([[0., 0., 1.], [.6, -.2, 1.], [-1.7, .25, 1.], [.2, -.87, 1.],
                               [.18, 1.18, 1.], [1.85, .16, 1.]])
        colors = [(1,0,0), (0,1,0), (0,0,1), (1,1,0), (1,0,1), (0,1,1)]
        vec = lambda values: " ".join(str(x) for x in values)
        for side in ("right", "left"):
            faces = "".join(f'<camera name="{side}_wrist_{n}" quat="{vec(q)}" fovy="90"/>'
                            for n, q in camera_orientations(mount))
            geoms = "".join(f'<geom name="g{i}" type="sphere" size=".015" pos="{vec(GL_TO_OPTICAL @ ray)}" '
                            f'rgba="{vec(color)} 1"/>' for i, (ray, color) in enumerate(zip(directions, colors)))
            model = mujoco.MjModel.from_xml_string(
                '<mujoco><visual><global offwidth="512" offheight="512"/>'
                '<headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/></visual>'
                f'<worldbody>{faces}{geoms}</worldbody></mujoco>'
            )
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            wrist = WristCamera(model, side)
            try:
                raw, policy, mask = wrist.capture(data, model.geom("g1").id)
                meta = wrist.metadata
                K, D = np.array(meta["camera_matrix"]), np.array(meta["distortion"])
                expected, _ = cv2.fisheye.projectPoints(directions[None], np.zeros(3), np.zeros(3), K, D)
                for uv, clr in zip(expected[0], colors):
                    pixels = np.all(np.where(np.array(clr), raw > 170, raw < 50), axis=2)
                    y, x = np.nonzero(pixels)
                    self.assertGreater(len(x), 2)
                    np.testing.assert_allclose([x.mean(), y.mean()], uv, atol=1.8)
                self.assertFalse(raw[0, 0].any())
                y, x = np.nonzero(mask)
                f = 196 / np.tan(np.deg2rad(meta["rectified_hfov_deg"] / 2))
                np.testing.assert_allclose([x.mean(), y.mean()],
                                           [195.5 + .6*f, 111.5 - .2*f*224/220.5], atol=1.5)
                _, jpeg = cv2.imencode(".jpg", raw[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                np.testing.assert_array_equal(policy[:, :, ::-1], wrist.policy.decode(jpeg, wrist.hand))
            finally:
                wrist.close()

    def test_recorded_hand_landmarks(self):
        hands = json.loads((FIXTURES / "mujoco_wrist_landmarks.json").read_bytes())["hands"]
        mounts = json.loads((ROOT / "wrist_mounts.json").read_bytes())
        f = 196 / np.tan(np.deg2rad(50))
        for side, frames in hands.items():
            def arrays(group):
                points = [point for frame in frames[group] for point in frame["points"]]
                return np.array([p[1] for p in points]), np.array([p[2] for p in points])

            def error(v, xyz, uv):
                optic = (xyz - v[3:]) @ Rotation.from_rotvec(v[:3]).as_matrix()
                pixels = optic[:, :2] / np.maximum(.015, optic[:, 2:]) * [f, f*224/220.5] + [195.5, 111.5]
                return (pixels - uv).ravel()

            nominal = Rotation.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]]).as_rotvec()
            fit = least_squares(error, np.r_[nominal, [0., 0., .04]], args=arrays("fit"),
                                loss="soft_l1", f_scale=3, x_scale=[.5]*3 + [.05]*3)
            mount = mounts[side]
            np.testing.assert_allclose(fit.x[3:], mount["pos"], atol=2e-5)
            rot = Rotation.from_quat(np.roll(mount["quat_wxyz"], -1)).as_matrix() @ GL_TO_OPTICAL
            np.testing.assert_allclose(Rotation.from_rotvec(fit.x[:3]).as_matrix(), rot, atol=2e-4)
            xyz, uv = arrays("check")
            self.assertEqual(len(xyz), mount["check_landmarks"])
            self.assertTrue(((xyz - mount["pos"]) @ rot)[:, 2].min() > 0)
            distances = np.linalg.norm(error(fit.x, xyz, uv).reshape(-1, 2), axis=1)
            self.assertAlmostEqual(np.median(distances), mount["check_median_px"], delta=.1)


if __name__ == "__main__":
    unittest.main()
