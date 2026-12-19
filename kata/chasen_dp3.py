"""Chasen DP3 preprocessing shared by recorded demonstrations and inference."""
import base64

import numpy as np

MIN_HAND_POINTS = 16
PAIR_SHAPE = (2, 1024, 3)


def pack_pair(reference, current):
    """Preserve the policy's float32 XYZ bits through both JSON hops."""
    pair = np.asarray((reference, current), dtype='<f4', order='C')
    if pair.shape != PAIR_SHAPE or not np.isfinite(pair).all():
        raise ValueError("Invalid DP3 point cloud pair")
    return {"xyz_f32_le": base64.b64encode(pair).decode("ascii")}


def unpack_pair(pair):
    if not isinstance(pair, dict):
        # Older clients and offline evaluations pass the two arrays directly.
        return np.asarray(pair, np.float32)
    encoded = pair.get("xyz_f32_le")
    if set(pair) != {"xyz_f32_le"} or not isinstance(encoded, str) or len(encoded) != 32768:
        raise ValueError("Invalid DP3 point cloud encoding")
    raw = base64.b64decode(encoded, validate=True)
    return np.frombuffer(raw, dtype='<f4').reshape(PAIR_SHAPE).copy()


def crop(points, center, axes, floor, pose):
    """Registered D435 XYZ in v4 root, stride 2. Floor is object-relative Z."""
    p = points[np.sum((points-center)**2, axis=1) <= .1**2]
    local = (p-center) @ axes
    palm = (p-pose[:3, 3]) @ pose[:3, :3]
    above = local[:, 2] > floor + .014
    whisk = above & (local[:, 2] < .055) & (np.sum(local[:, :2]**2, axis=1) < .039**2)
    hand = above & (palm[:, 0] > -.193) & (palm[:, 0] < .023) & (abs(palm[:, 1]) < .083) & (abs(palm[:, 2]) < .079)
    keep = whisk | hand
    return local[keep], whisk[keep]


def observe(points, whisk, rng):
    """Count before sampling to keep the trigger independent of random draws."""
    counts = (int(whisk.sum()), int((~whisk).sum()))
    if not len(points):
        return None, None, counts
    pick = rng.choice(len(points), 1024, replace=len(points) < 1024)
    if counts[1] >= MIN_HAND_POINTS and whisk[pick].all():
        pick[0] = np.flatnonzero(~whisk)[0]
    return points[pick].astype('f'), whisk[pick], counts


class ChasenDP3:
    """Create once per grasp with the unobstructed reference and fixed frame."""
    def __init__(self, reference, center, axes, floor, predict, rng):
        self.reference = reference.copy()
        self.center, self.axes, self.floor = center, axes, floor
        self.predict, self.rng = predict, rng
        self.started = False

    def step(self, points, pose):
        pts, whisk = crop(points, self.center, self.axes, self.floor, pose)
        cloud, _, counts = observe(pts, whisk, self.rng)
        if cloud is None or (not self.started and counts[1] < MIN_HAND_POINTS):
            return None
        self.started = True
        return self.predict(np.stack([self.reference, cloud]))


def object_frame(center, plane):
    n = np.asarray(plane['normal'], float)
    length = np.linalg.norm(n)
    if not .99 < length < 1.01 or n[2] < .95:
        raise ValueError("Invalid chasen table normal")
    n /= length
    y = np.cross(n, [1., 0., 0.])
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, n), y, n]), -float(center @ n + plane['plane_offset'])


def sphere(frame, mount, center, radius=.1):
    from kaina_policy.foreground_pointcloud import depth_rays
    depth = np.ndarray((frame['height'],frame['width']), '<u2', frame['depth_z16'],
                       strides=(frame['depth_stride'],2))[::2,::2]
    rays = depth_rays(frame['calibration'], stride=2).astype('f') @ mount[:3,:3].astype('f').T
    xyz = rays * np.float32(frame['depth_scale']) * depth[...,None] + mount[:3,3].astype('f')
    return xyz[(depth > 0) & (np.sum((xyz-center)**2, axis=2) <= radius**2)]


def utensil_crop(points, center, axes, floor, pose, name, reference=None):
    """Isolate cloth/lid and new points near the right hand from fixed-camera depth."""
    from scipy.spatial import cKDTree
    p = points[np.sum((points-center)**2, axis=1) <= .1**2]
    local = (p-center) @ axes
    cloth = name == 'chakin'
    above = local[:,2] > floor + (.009 if cloth else .014)
    obj = above & (local[:,2] < (.028 if cloth else .015))
    obj &= np.linalg.norm(local[:,:2],axis=1) < (.055 if cloth else .042)
    if reference is None:
        return local[obj], np.ones(obj.sum(),bool), cKDTree(local)
    palm = (p-pose[:3,3]) @ pose[:3,:3]
    hand = above & (palm[:,0]>-.193) & (palm[:,0]<.023) & (np.abs(palm[:,1])<.083) & (np.abs(palm[:,2])<.079)
    hand &= local[:,2] > (.012 if cloth else -.015)
    hand[hand] = reference.query(local[hand],distance_upper_bound=.010)[0] >= .010
    keep = obj | hand
    return local[keep], ~hand[keep], reference


# Fixed training table orientation shared by both hand-specific bowl datasets.
BOWL_AXES = np.array([[0.9999597232607587, -1.6940658945086007e-21, 0.008975068594003032],
                      [-1.2267398615823935e-05, 0.9999990658865852, 0.0013667755735265606],
                      [-0.00897506021027106, -0.0013668306250072312, 0.9999587891849667]])


def bowl_crop(points, center, pose=None, *, left_background=None):
    local = (points - center) @ BOWL_AXES
    keep = (np.sum(local**2, axis=1) <= .1**2) & (local[:, 2] > -.026)
    if pose is None:
        return local[keep], np.ones(keep.sum(), dtype=bool)
    palm = (points[keep] - pose[:3, 3]) @ pose[:3, :3]
    hand = ((palm[:, 0] > -.193) & (palm[:, 0] < .023)
            & (abs(palm[:, 1]) < .083) & (abs(palm[:, 2]) < .079))
    # After left-hand entry, allow a positive palm-Z margin only for
    # foreground points. Never expand the cloud supplied to the policy.
    if left_background is not None and hand.sum() < MIN_HAND_POINTS:
        from scipy.spatial import cKDTree
        margin = ((palm[:, 0] > -.193) & (palm[:, 0] < .023)
                  & (abs(palm[:, 1]) < .083) & (palm[:, 2] >= .079) & (palm[:, 2] < .095))
        if margin.any():
            distance, _ = cKDTree(left_background).query(local[keep][margin], distance_upper_bound=.010)
            hand[margin] = distance >= .010
    return local[keep], ~hand
