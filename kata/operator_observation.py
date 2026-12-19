"""Compact, time-matched D435 observations for the Foxglove operator panel."""
import base64
from copy import copy
from functools import lru_cache
import logging
from pathlib import Path

import cv2
import numpy as np
from kaina_policy.foreground_pointcloud import depth_rays
from kaina_policy.integrations.table_geometry import rotation_from_camera
from policies.reference_replay.pick_place_vision import SAMPLE_STRIDE

from .modules import read, run_dir, step_dir, write
from .grasp_display import surface_pose
from .tool_pose import SurfaceModel

DISPLAY_STRIDE = 8


@lru_cache(maxsize=1)
def tool_catalog():
    return read(Path("/kata/library/operator-tools/catalog.json"))


@lru_cache(maxsize=1)
def cloth_mesh():
    data = read(Path("/kata/library/operator-tools/pose-models.json"))
    points = np.asarray(data["models"]["tea_cloth"]["points"]) * data["unit_m"]
    return SurfaceModel(points, tool_catalog()["tea_cloth"]["yaw_symmetry_order"])


def display_surface(name, points, center, quality):
    try:
        # Share the mesh and spatial index, keeping each frame's fit independent.
        mesh = copy(cloth_mesh()) if name == "tea_cloth" else None
        quality["display_pose"] = surface_pose(name, points, center, quality["table_plane"],
                                              tool_catalog()[name], quality.get("body_radii_m"), mesh)
    except (OSError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        logging.warning("D435 %s display orientation: %s", name, exc)


def publish_grasp(job, name, shot):
    try:
        write(run_dir(job) / f"operator-{name}-grasp.json", shot)
    except OSError as exc:
        logging.warning("D435 %s grasp display: %s", name, exc)
    return shot


def publish_cup_mask(job, frame, selected):
    """Publish the detector's accepted depth cells in the aligned D435 color image."""
    try:
        height, width = frame["height"], frame["width"]
        if selected is None:
            pixels = np.zeros((height, width), dtype=np.uint8)
        else:
            cells = selected.astype(np.uint8) * 255
            pixels = cells.repeat(SAMPLE_STRIDE, axis=0).repeat(SAMPLE_STRIDE, axis=1)[:height, :width]
            if pixels.shape != (height, width):
                raise ValueError("D435 detector grid and color dimensions differ")
        ok, png = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ValueError("Cannot encode D435 cup mask")
        write(run_dir(job) / "operator-d435-cup-mask.json",
              dict(timestamp_ns=frame["timestamp_ns"], frame_id="d435_color_optical_frame",
                   png=base64.b64encode(png).decode("ascii")))
    except (OSError, KeyError, TypeError, ValueError, cv2.error) as exc:
        logging.warning("D435 cup mask: %s", exc)


def camera_mount(config, assets):
    prior = read(assets / Path(config["reference"]["robot_camera_prior"]).name)
    if prior["coordinate_frame"] != config["ee_frame"]:
        raise ValueError("D435 mount frame differs")
    mount = np.eye(4)
    mount[:3, :3] = rotation_from_camera(prior["camera"])
    mount[:3, 3] = prior["camera"]["position"]
    return mount


def color_cloud(frame, mount):
    height, width = frame["height"], frame["width"]
    rgb = cv2.imdecode(np.frombuffer(frame["color"], dtype=np.uint8), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape[:2] != (height, width):
        raise ValueError("D435 color and aligned depth dimensions differ")
    depth = np.ndarray((height,width), dtype="<u2", buffer=frame["depth_z16"], strides=(frame["depth_stride"],2))
    depth = depth[::DISPLAY_STRIDE,::DISPLAY_STRIDE].astype(np.float32) * frame["depth_scale"]
    rays = depth_rays(frame["calibration"], stride=DISPLAY_STRIDE)
    valid = (depth >= .15) & (depth <= 2.) & np.isfinite(rays).all(axis=-1)
    optical = rays[valid] * depth[valid,None]
    xyz = optical @ mount[:3,:3].T + mount[:3,3]
    rgb = rgb[::DISPLAY_STRIDE,::DISPLAY_STRIDE,::-1][valid]
    # Quantize only the display copy, in the robot frame. The detector consumes full precision.
    xyz_mm = np.rint(xyz * 1000).astype("<i2")
    return dict(count=len(xyz), xyz_mm_le=base64.b64encode(xyz_mm.tobytes()).decode(),
                rgb=base64.b64encode(rgb.tobytes()).decode())


def detection_view(frame, coordinate_frame, detection, handover):
    objects = []
    if detection is not None:
        anchors, quality = detection
        name = "handover_cup" if handover else "right_cup"
        objects.append(dict(id=name, label="カップ（受け渡し）" if handover else "カップ（右側）",
                            position_m=np.asarray(anchors[name])[:3,3].tolist(), bounds_m=quality[name]["bounds"],
                            **quality.get("display_pose", {})))
    return dict(frame=coordinate_frame, camera="D435", timestamp_ns=str(frame["timestamp_ns"]),
                sequence=str(frame["sequence"]), objects=objects,
                **({"session":str(frame["session_id"])} if "session_id" in frame else {}))


def observation(frame, mount, coordinate_frame, detection, handover):
    return dict(detection_view(frame, coordinate_frame, detection, handover), cloud=color_cloud(frame, mount))


def publish(job, phase, data):
    """Image data stays beside the run. Executor receives the observation identity and positions."""
    step = step_dir(job)
    step.mkdir(exist_ok=True)
    packet = dict(data, phase=phase, step=job["step"], mode=job["mode"], run_id=job["run_id"])
    write(step / "operator-observation.json", packet)
    write(run_dir(job) / "latest-observation.json",
          dict(step=job["step"], timestamp_ns=packet.get("timestamp_ns"), available="timestamp_ns" in packet and "error" not in packet))
    return {k:packet[k] for k in ("step","timestamp_ns","objects") if k in packet}


def record_view(job, phase, frame, make_data):
    try:
        return publish(job, phase, make_data())
    except (OSError, KeyError, TypeError, ValueError, cv2.error) as exc:
        logging.warning("D435 operator observation: %s", exc)
        return publish(job, phase, dict(timestamp_ns=str(frame.get("timestamp_ns","")), objects=[], error=str(exc)))
