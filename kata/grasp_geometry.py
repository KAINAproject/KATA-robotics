"""Locate the handoff on the replayed palm path using the measured grasp landmark."""
from functools import lru_cache
from hashlib import sha256
import json
from math import dist, isfinite
from pathlib import Path


@lru_cache(maxsize=4)
def geometry(root, checksum):
    if len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum):
        raise ValueError("Invalid grasp recording digest")
    path = Path(root)/"grasp-approaches"/checksum/"manifest.json"
    data = path.read_bytes()
    if sha256(data).hexdigest() != checksum:
        raise ValueError("Grasp landmarks differ from the installed recording")
    return json.loads(data)


def first_entry(positions, target, radius):
    if not isfinite(radius) or radius <= 0 or len(target) != 3 or not all(map(isfinite, target)):
        raise ValueError("Invalid taught grasp position or entry radius")
    for offset, xyz in enumerate(positions):
        if len(xyz) != 3 or not all(map(isfinite, xyz)):
            raise ValueError("Invalid replay palm position")
        if dist(xyz, target) <= radius:
            return offset
    raise ValueError("教示の接近軌道が把持位置の開始半径に入りません")


def grasp_window(config, name, root=Path("/sadocomplete")):
    spec = config["grasps"][name]
    if "grasp_control" not in config:
        return spec
    rules = config["grasp_control"]
    info = geometry(root, rules["recording_sha256"])
    ref = config["reference"]
    if (info["reference_sha256"] != ref["bundle_sha256"] or info["ee_frame"] != config["ee_frame"]
            or (info["session"],info["episode"],info["fps"]) != (ref["session"],ref["episode"],ref["fps"])):
        raise ValueError("Grasp landmarks belong to a different teaching")
    row = info["grasps"][name]
    if row["side"] != spec["side"] or row["rejoin_frame"] != spec["end_frame"]:
        raise ValueError("Wrong grasp side or teach-to-grasp handoff")
    offset = first_entry(row["replay_xyz_m"], row["grasp_xyz_m"], rules["entry_radius_m"])
    entry = row["approach_frame"] + offset
    if not entry < row["rejoin_frame"] <= row["grasp_frame"] <= row["recorded_until_frame"]:
        raise ValueError("The taught hand cannot enter the grasp region before closure")
    # The old recording window ends with open fingers. Rejoin the teaching at its grasp landmark.
    return dict(spec, start_frame=entry, end_frame=row["grasp_frame"], preclosure_frame=row["rejoin_frame"],
                grasp_xyz_m=row["grasp_xyz_m"], grasp_frame=row["grasp_frame"],
                approach_frame=row["approach_frame"], recorded_until_frame=row["recorded_until_frame"],
                wrist_path=f'grasp-approaches/{rules["recording_sha256"]}/{name}-wrist.npz',
                wrist_sha256=row["wrist_sha256"])


def grasp_windows(config, root):
    return {name: grasp_window(config, name, root) for name in config["grasps"]}


class GraspConvergence:
    """Require fresh small policy corrections and a compact cluster at the taught grasp."""
    def __init__(self, rules, target, fps):
        self.target = tuple(target)
        self.translation = rules["prediction_translation_m"]
        self.radius = rules["settled_radius_m"]
        self.spread = rules["settled_spread_m"]
        duration = rules["settled_seconds"]
        if not all(isfinite(x) and x > 0 for x in (self.translation, self.radius, self.spread, duration, fps)):
            raise ValueError("Invalid grasp convergence thresholds")
        self.dwell_ns = round(duration * 1e9)
        self.gap_ns = round(2e9 / fps)
        self.last_ns = None
        self.samples = []

    def observe(self, stamp, xyz):
        if len(xyz) != 3 or not all(map(isfinite, xyz)):
            raise ValueError("Invalid measured palm")
        if self.last_ns is not None:
            if stamp <= self.last_ns:
                raise ValueError("Grasp measurements must advance")
            if stamp - self.last_ns > self.gap_ns:
                self.samples.clear()
        self.last_ns = stamp
        distance = dist(xyz, self.target)
        if distance > self.radius:
            self.samples.clear()
            return distance
        # Keep a consecutive cluster with bounded pairwise spread.
        for i in range(len(self.samples)-1, -1, -1):
            if dist(self.samples[i][1], xyz) > self.spread:
                del self.samples[:i+1]
                break
        self.samples.append((stamp, tuple(xyz)))
        while len(self.samples) > 3 and stamp-self.samples[1][0] >= self.dwell_ns:
            del self.samples[0]
        return distance

    def update(self, stamp, xyz, first_waypoint):
        if len(first_waypoint) != 6 or not all(map(isfinite, first_waypoint)):
            raise ValueError("Invalid predicted command")
        distance = self.observe(stamp, xyz)
        translation = dist(first_waypoint[:3], (0, 0, 0))
        count = len(self.samples)
        elapsed = stamp - self.samples[0][0] if count else 0
        return dict(translation_m=translation, distance_m=distance, samples=count, dwell_ns=elapsed,
                    converged=translation <= self.translation and count >= 3 and elapsed >= self.dwell_ns)
