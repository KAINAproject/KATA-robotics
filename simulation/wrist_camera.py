"""Render the two recorded, upright USB lenses and reproduce KATA's real policy input."""

from hashlib import sha256
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from geometry import Camera, ROOT

# Each face is given by its right and forward axes in the upright optical frame.
FACES = {
    "front": ((1, 0, 0), (0, 0, 1)),
    "right": ((0, 0, -1), (1, 0, 0)),
    "left": ((0, 0, 1), (-1, 0, 0)),
    "top": ((1, 0, 0), (0, -1, 0)),
    "bottom": ((1, 0, 0), (0, 1, 0)),
    "back": ((-1, 0, 0), (0, 0, -1)),
}
GL_TO_OPTICAL = np.diag([1, -1, -1])
FACE_SIZE = 512
NATIVE_SIZE = (1280, 720)


def face_basis(name):
    right, forward = FACES[name]
    return np.column_stack((right, np.cross(forward, right), forward))


def adjusted_mount(mount, rotvec_deg):
    """Apply a per-trial rotation in the calibrated MuJoCo camera frame."""
    if not np.any(rotvec_deg):
        return mount
    original = Rotation.from_quat(np.roll(mount["quat_wxyz"], -1))
    adjusted = original * Rotation.from_rotvec(np.radians(rotvec_deg))
    return dict(pos=mount["pos"], quat_wxyz=np.roll(adjusted.as_quat(), 1).tolist(),
                method="per-trial simulated view alignment", rotation_deg=list(rotvec_deg), calibrated_mount=mount)


def camera_orientations(mount):
    front = Rotation.from_quat(np.roll(mount["quat_wxyz"], -1)).as_matrix()
    for face in FACES:
        rot = front @ GL_TO_OPTICAL @ face_basis(face) @ GL_TO_OPTICAL
        yield face, np.roll(Rotation.from_matrix(rot).as_quat(), 1)


def native_rays(K, D):
    width, height = NATIVE_SIZE
    y, x = np.mgrid[:height, :width].astype(np.float32)
    x = (x - K[0, 2]) / K[0, 0]
    y = (y - K[1, 2]) / K[1, 1]
    radius = np.hypot(x, y)
    # Invert OpenCV's measured fisheye polynomial, including the outer rays past 90°.
    theta = np.linspace(0, np.pi, 32769)
    squared = theta**2
    radii = theta * (1 + squared * np.polynomial.polynomial.polyval(squared, D))
    turning = np.flatnonzero(np.diff(radii) <= 0)
    stop = int(turning[0] + 1) if turning.size else len(theta)
    if radius.max() > radii[stop - 1]:
        raise ValueError("Wrist lens coefficients do not cover the native sensor")
    angle = np.interp(radius, radii[:stop], theta[:stop]).astype(np.float32)
    scale = np.divide(np.sin(angle), radius, out=np.ones_like(angle), where=radius > 0)
    return np.stack((x * scale, y * scale, np.cos(angle)), axis=-1)


class WristCamera:
    def __init__(self, model, side):
        self.side = side
        self.hand = ("right", "left").index(side)
        source = (ROOT / "camera.json").read_bytes()
        cfg = json.loads(source)
        spec = cfg["cameras"]["wrist_" + side]
        self.metadata = dict(
            serial=spec["serial"], native_size=list(NATIVE_SIZE),
            source="visual_servo_dp/camera.json",
            calibration_sha256=sha256(source).hexdigest(), camera_matrix=spec["camera_matrix"],
            distortion=spec["distortion"], rectified_hfov_deg=cfg["rectified_horizontal_fov_degrees"],
            capture_rotation_deg=180, lens_rms_px=spec["reprojection_rms_px"],
        )
        footprints = json.loads(Path(__file__).with_name("wrist_apertures.json").read_text())
        aperture = footprints[side]
        coarse = np.zeros((180, 320), np.uint8)
        cv2.fillConvexPoly(coarse, np.asarray(aperture["outline_320x180"], np.int32), 1)
        valid = cv2.resize(coarse, NATIVE_SIZE, interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        self.metadata["aperture_heldout_iou"] = aperture["heldout_iou"]
        self.policy = Camera()
        rays = native_rays(np.array(spec["camera_matrix"]), np.array(spec["distortion"]))
        axis = np.argmax(np.abs(rays), axis=-1)
        self.regions = []
        for face in FACES:
            right, down, forward = face_basis(face).T
            dim = np.argmax(np.abs(forward))
            selected = valid & (axis == dim) & (rays[:, :, dim] * forward[dim] > 0)
            ys, xs = np.nonzero(selected)
            if not len(xs):
                continue
            roi = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
            region = rays[roi]
            depth = np.maximum(region @ forward, 0.001)
            mx = (region @ right / depth + 1) * (FACE_SIZE / 2) - 0.5
            my = (region @ down / depth + 1) * (FACE_SIZE / 2) - 0.5
            self.regions.append((side + "_wrist_" + face, roi, selected[roi],
                                 mx.astype(np.float32), my.astype(np.float32)))
        self.renderer = mujoco.Renderer(model, FACE_SIZE, FACE_SIZE)

    def capture(self, data, target_geom=None):
        width, height = NATIVE_SIZE
        raw = np.zeros((height, width, 3), dtype=np.uint8)
        labels = None if target_geom is None else np.zeros((height, width), dtype=np.uint8)
        for name, roi, selected, mx, my in self.regions:
            self.renderer.update_scene(data, camera=name)
            pixels = cv2.remap(self.renderer.render(), mx, my, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            raw[roi][selected] = pixels[selected]
            if labels is not None:
                self.renderer.enable_segmentation_rendering()
                try:
                    ids = self.renderer.render()
                finally:
                    self.renderer.disable_segmentation_rendering()
                visible = ((ids[:, :, 0] == target_geom) & (ids[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM))
                pixels = cv2.remap(visible.astype(np.uint8), mx, my, cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_REPLICATE)
                labels[roi][selected] = pixels[selected]

        # The calibration images and the stored JPEGs are already upright after capture.
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(raw, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("Could not encode the native wrist frame")
        bgr = self.policy.decode(jpeg, self.hand)
        mask = None
        if labels is not None:
            half = cv2.resize(labels, (640, 360), interpolation=cv2.INTER_NEAREST_EXACT)
            rect = cv2.remap(half, *self.policy.maps[self.hand], cv2.INTER_NEAREST)
            rect = cv2.resize(rect, (392, 220), interpolation=cv2.INTER_NEAREST_EXACT)
            mask = cv2.resize(rect, (392, 224), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        return raw, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mask

    def close(self):
        self.renderer.close()
