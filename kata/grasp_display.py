"""Orient a display mesh from the depth surface accepted by the grasp detector."""
import numpy as np
from scipy.spatial.transform import Rotation

from .tool_pose import bowl_rim, rotation_between


def spout_heading(offsets, normal, radii):
    # The calibrated spout is the only part of the kettle extending this far
    # beyond the body at mid-body height. Reject scattered or competing returns.
    height = offsets @ normal
    flat = offsets - height[:, None] * normal
    radial = np.linalg.norm(flat, axis=1)
    radius = np.mean(radii[:2])
    tip = ((radial > 1.10 * radius) & (radial < 2.05 * radius)
           & (height > -.20 * radii[2]) & (height < .92 * radii[2]))
    outer = tip & (radial > 1.32 * radius)
    if outer.sum() >= 18:
        tip = outer
    if tip.sum() < 18 or np.quantile(radial[tip], .85) < 1.17 * radius:
        return None
    units = flat[tip] / radial[tip, None]
    average = units.mean(axis=0)
    if np.linalg.norm(average) < .9:
        return None
    direction = average / np.linalg.norm(average)
    agree = units @ direction > np.cos(np.deg2rad(17))
    if agree.mean() < .82 or np.ptp(np.quantile(height[tip][agree], [.05, .95])) < .18 * radii[2]:
        return None
    # A spout rises outward from the wall. A stand leg or adjacent object
    # extending to the same radius does not supply that signed landmark.
    forward = flat @ direction
    base = ((forward > .94 * radius) & (forward < 1.20 * radius)
            & (np.linalg.norm(flat - forward[:, None] * direction, axis=1) < .35 * radius)
            & (height > -.45 * radii[2]) & (height < radii[2]))
    if base.sum() >= 10 and np.median(height[tip][agree]) > np.median(height[base]) + .08 * radii[2]:
        return direction
    return None


def surface_pose(name, points, center, plane, spec, radii=None, mesh=None):
    normal = np.asarray(plane["normal"], dtype=float)
    table = np.eye(4)
    table[:3, :3] = rotation_between(np.array([0., 0., 1.]), normal)
    table[:3, 3] = -plane.get("plane_offset", 0.) * normal
    rotation = table[:3, :3]
    size = spec["size_m"]
    method, kind = "table_support", "axis_only"
    offset = points - center
    pose = {}
    if name == "tea_bowl":
        axis = bowl_rim(points, center, max(size[:2]), table)
        supported = np.quantile(points @ normal + plane.get("plane_offset", 0.), .04) < .034
        if axis is not None and not (supported and axis @ normal > np.cos(np.deg2rad(22))):
            rotation = rotation_between(normal, axis) @ rotation
            method = "rim_fit"
    elif name == "kettle":
        direction = spout_heading(offset, normal, radii)
        kind = "ambiguous"
        if direction is not None:
            # Match the signed heading of the GLB's calibrated local spout.
            local = rotation.T @ direction
            axis = spec["spout_axis"]
            yaw = np.arctan2(local[1], local[0]) - np.arctan2(axis[1], axis[0])
            rotation = rotation @ Rotation.from_euler("z", yaw).as_matrix()
            method, kind = "depth_spout", "full"
    elif name == "tea_cloth":
        # Match the folded surface when its nearly square outline alone cannot resolve yaw.
        if mesh is not None and (fit := mesh.fit(points, center, table)) is not None:
            return {k: fit[k] for k in ("orientation_xyzw", "orientation_constraint", "method", "fit_rmse_m")}
        xy = offset @ rotation[:, :2]
        spread, axes = np.linalg.eigh(np.cov(xy.T))
        if spread[1] > 1.35 * spread[0]:
            axis = axes[:, 1]
            long_axis = spec["long_axis_xy"]
            yaw = np.arctan2(axis[1], axis[0]) - np.arctan2(long_axis[1], long_axis[0])
            rotation = rotation @ Rotation.from_euler("z", yaw).as_matrix()
            method, kind = "depth_axis", "symmetric"
    elif name == "tea_caddy":
        pose["model_anchor_m"] = [0., 0., size[2] / 2]
    elif name == "tea_whisk":
        spread, axes = np.linalg.eigh(np.cov(offset.T))
        axis = axes[:, -1]
        if axis @ normal < 0:
            axis = -axis
        if spread[-1] > 1.5 * spread[-2] and axis @ normal > .55:
            rotation = rotation_between(normal, axis) @ rotation
            method = "depth_axis"
        # The grasp detector sees the upper section. Align its observed top
        # with the top of the full whisk, including the part below the cutoff.
        top = np.quantile(offset @ rotation[:, 2], .98)
        pose["model_anchor_m"] = [0., 0., float(np.clip(size[2] / 2 - top, 0, size[2] / 2))]
    return dict(pose, orientation_xyzw=Rotation.from_matrix(rotation).as_quat().tolist(),
                method=method, orientation_constraint=kind)
