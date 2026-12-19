"""Stabilize operator overlays in robot coordinates, after detection and grasp tracking."""
from collections import deque
from itertools import combinations
from math import acos, dist, hypot, radians

from scipy.spatial.transform import Rotation

from .tool_pose import equivalent_rotation


POSITION_SAMPLES = 3
ROTATION_SAMPLES = 6
MAX_SAMPLE_GAP_NS = 750_000_000
ROTATION_DEADBAND = radians(15)


def rotation_distance(a, b):
    # Unit quaternions q and -q describe the same rotation.
    dot = sum(x * y for x, y in zip(a, b)) / (hypot(*a) * hypot(*b))
    return 2 * acos(min(1., abs(dot)))


class RestingValue:
    """Latch a position or rotation until fresh samples agree it has moved."""
    def __init__(self, deadband, distance, samples, *, require_cluster=False):
        self.deadband = deadband
        self.distance = distance
        self.value = None
        self.stamp = -1
        self.recent = deque(maxlen=samples)
        self.require_cluster = require_cluster
        self.moving = False

    def update(self, value, stamp, source, held):
        fresh = source not in ("last_seen", "last_estimate") and stamp > self.stamp
        if self.value is None or held:
            self.recent.clear()
            self.moving = False
            if self.value is None or fresh or source == "hand_estimate":
                self.value = value
            self.stamp = max(self.stamp, stamp)
            return self.value
        if not fresh:
            return self.value
        if stamp - self.stamp > MAX_SAMPLE_GAP_NS:
            self.recent.clear()
            self.moving = False
        self.stamp = stamp
        if not self.moving and self.distance(self.value, value) <= self.deadband:
            self.recent.clear()
            return self.value
        self.recent.append(value)
        if len(self.recent) < self.recent.maxlen:
            return self.value

        diameter = max(self.distance(a, b) for a, b in combinations(self.recent, 2))
        clustered = diameter <= self.deadband * .55
        if self.require_cluster and not clustered:
            return self.value
        if not self.moving:
            # Opposite-side noise or an isolated jump cannot confirm a displacement.
            departure = max(self.distance(self.value, p) for p in self.recent)
            if diameter > .85 * departure:
                return self.value
        # Use the most central actual sample. A single outlier cannot drag the pose.
        self.value = min(self.recent, key=lambda a: sum(self.distance(a, b) for b in self.recent))
        self.moving = not clustered
        if not self.moving:
            self.recent.clear()
        return self.value


class DisplayToolPoses:
    def __init__(self, catalog):
        self.catalog = catalog
        self.positions = {}
        self.rotations = {}
        self.resolved_headings = set()

    def update(self, objects, stamp, holding):
        result = []
        for obj in objects:
            ident = obj["id"]
            p = obj.get("position_m")
            if p is None:
                result.append(obj)
                continue
            spec = self.catalog.get(ident, {})
            if ident not in self.positions:
                size = obj.get("model_size_m") or spec.get("size_m", (.1,))
                # Larger visible surfaces have a noisier fitted centre.
                radius = max(.012, min(.025, .16 * max(size)))
                self.positions[ident] = RestingValue(radius, dist, POSITION_SAMPLES)
            ps = obj.get("position_source", "observed")
            qs = obj.get("orientation_source", "mesh_fit")
            held = ident in holding or ps == "hand_estimate" or qs == "hand_estimate"
            seen = int(obj.get("observed_ns") or stamp or 0)
            center = self.positions[ident].update(p, seen, ps, held)
            shown = dict(obj, position_m=center)
            if center != p and "bounds_m" in obj:
                offset = [x - y for x, y in zip(center, p)]
                shown["bounds_m"] = [[round(x + d, 4) for x, d in zip(corner, offset)]
                                     for corner in obj["bounds_m"]]

            q = obj.get("orientation_xyzw")
            track = self.rotations.get(ident)
            unresolved = obj.get("orientation_constraint") in ("axis_only", "ambiguous")
            if track is not None and (q is None or (
                    unresolved and ident in self.resolved_headings and qs != "hand_estimate")):
                # Partial fits can tilt as well as spin. Do not let them confirm a turn.
                shown["orientation_xyzw"] = track.value
                seen = int(obj.get("orientation_observed_ns") or stamp or 0)
                if seen > track.stamp and qs not in ("last_seen", "last_estimate"):
                    track.recent.clear()
                    track.stamp = seen
            elif q is not None:
                if (ident not in self.resolved_headings and obj.get("orientation_constraint") in {"full", "symmetric"}
                        and qs not in ("hand_estimate", "last_seen", "last_estimate")):
                    # An upright support plane can arrive before the spout or fold
                    # becomes visible. Its arbitrary yaw must not delay the first fix.
                    self.rotations.pop(ident, None)
                    self.resolved_headings.add(ident)
                if ident not in self.rotations:
                    # A partly occluded GLB can flip between fits at the same centre.
                    self.rotations[ident] = RestingValue(ROTATION_DEADBAND, rotation_distance,
                                                         ROTATION_SAMPLES, require_cluster=True)
                track = self.rotations[ident]
                seen = int(obj.get("orientation_observed_ns") or stamp or 0)
                order = (0 if unresolved
                         else spec.get("yaw_symmetry_order", 1))
                if (not held and order != 1 and track.value is not None and seen > track.stamp
                        and qs not in ("last_seen", "last_estimate")):
                    # Keep the displayed twist when depth can only resolve a vessel's axis.
                    measured = Rotation.from_quat(q).as_matrix()
                    prior = Rotation.from_quat(track.value).as_matrix()
                    q = Rotation.from_matrix(equivalent_rotation(measured, prior, order)).as_quat().round(7).tolist()
                shown["orientation_xyzw"] = track.update(q, seen, qs, held)
            result.append(shown)
        return result
