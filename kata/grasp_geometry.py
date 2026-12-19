"""Locate the handoff on the replayed palm path using the measured grasp landmark."""
from functools import lru_cache
from hashlib import sha256
import json
from math import dist, isfinite, radians, sin, sqrt
from pathlib import Path


FIXED_BOWL_SOURCES = frozenset({"fixed_depth", "fixed_sam3"})


@lru_cache(maxsize=1)
def bowl_kinematics():
    """Identify the FK that defines a bowl checkpoint's observations and targets."""
    from tools.reference_ee_kinematics import EE_LINKS, V4_URDF, model_contract
    aliases, signs = model_contract()
    bindings = sorted((name, joint, signs.get(name, 1)) for name, joint in aliases.items())
    return dict(urdf_sha256=sha256(Path(V4_URDF).read_bytes()).hexdigest(),
                joint_bindings_sha256=sha256(json.dumps(bindings).encode()).hexdigest(),
                palm_links=list(EE_LINKS), wrist_pitch_signs={
                    "right": signs.get("R_forearm_Revolute-20", 1),
                    "left": signs.get("L_forearm_Revolute-27", 1)})


DEPTH_LANDMARKS = {"kettle": "body_center", "chakin": "cloth_center", "chasen": "whisk_upper_center",
                   "kensui": "rim_center", "caddy": "lid_center"}
CUP_CLOSURE_ACTION = "腕を動かさず今の位置で指を閉じて茶碗を把持"
GRASP_NAMES = {"kettle": "やかん", "chakin": "茶巾", "chasen": "茶筅", "kensui": "建水", "caddy": "棗"}

# Successive palm movements in the shoulder frame (forward, outward on each side, up).
STARTUP_SEARCH_OFFSETS_M = ((-.040, 0., .045), (-.025, .045, .015))


def recorded_section(profile, first, last):
    for source in profile.get("recorded_sections", ()):
        pairs = source["frame_pairs"]
        if pairs[0][0] <= first < last <= pairs[-1][0]:
            return source
    return None


def object_position_source(spec):
    return spec.get("object_position_source", spec.get("bowl_position_source"))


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
    if pin := config.get("measured_grasps_sha256"):
        measured = geometry(root, pin)
        if name in measured["grasps"]:
            row = measured["grasps"][name]
            source = recorded_section(config, row["approach_frame"], row["recorded_until_frame"]) or config.get("recorded_grasp")
            radius = spec.get("entry_radius_m", rules["entry_radius_m"])
            if (not source or source["bundle_sha256"] != row["source_sha256"] or source["frame_pairs"] != row["frame_pairs"]
                    or measured["ee_frame"] != config["ee_frame"] or row["side"] != spec["side"] or row["entry_radius_m"] != radius):
                raise ValueError("Grasp landmarks differ from the selected measured trajectory")
            center = "reference_bowl_xyz_m" if name.endswith("-cup") else "reference_object_xyz_m"
            return dict(spec, **{center:row["reference_center_m"]}, alternate_grasp=None, measured_reference=source,
                        recorded_depth=row["recorded_depth"], grasp_xyz_m=row["grasp_xyz_m"], entry_radius_m=radius,
                        start_frame=row["start_frame"], approach_frame=row["approach_frame"], end_frame=row["grasp_frame"],
                        preclosure_frame=row["grasp_frame"], grasp_frame=row["grasp_frame"],
                        recorded_until_frame=row["recorded_until_frame"], wrist_path=f"grasp-approaches/{pin}/{name}-wrist.npz",
                        wrist_sha256=row["wrist_sha256"])
    info = geometry(root, rules["recording_sha256"])
    ref = config["reference"]
    if (info["reference_sha256"] != ref["bundle_sha256"] or info["ee_frame"] != config["ee_frame"]
            or (info["session"],info["episode"],info["fps"]) != (ref["session"],ref["episode"],ref["fps"])):
        raise ValueError("Grasp landmarks belong to a different teaching")
    row = info["grasps"][name]
    if row["side"] != spec["side"] or row["rejoin_frame"] != spec["end_frame"]:
        raise ValueError("Wrong grasp side or teach-to-grasp handoff")
    radius = spec.get("entry_radius_m", rules["entry_radius_m"])
    offset = first_entry(row["replay_xyz_m"], row["grasp_xyz_m"], radius)
    entry = row["approach_frame"] + offset
    if not entry < row["rejoin_frame"] <= row["grasp_frame"] <= row["recorded_until_frame"]:
        raise ValueError("The taught hand cannot enter the grasp region before closure")
    # The old recording window ends with open fingers. Rejoin the teaching at its grasp landmark.
    return dict(spec, entry_radius_m=radius, start_frame=entry, end_frame=row["grasp_frame"], preclosure_frame=row["rejoin_frame"],
                grasp_xyz_m=row["grasp_xyz_m"], grasp_frame=row["grasp_frame"],
                approach_frame=row["approach_frame"], recorded_until_frame=row["recorded_until_frame"],
                wrist_path=f'grasp-approaches/{rules["recording_sha256"]}/{name}-wrist.npz',
                wrist_sha256=row["wrist_sha256"])


def grasp_windows(config, root):
    return {name: grasp_window(config, name, root) for name in config["grasps"]}


def next_grasp_waypoint(positions, commanded_position, tolerance):
    distances = [dist(position, commanded_position) for position in positions]
    nearest = min(range(len(distances)), key=distances.__getitem__)
    return next((index for index in range(nearest, len(distances)) if distances[index] > tolerance), None)


def check_reference_grasp(convergence, measured, target, tolerance):
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Invalid reference grasp tolerance")
    distance = dist(measured, target)
    if not isfinite(distance):
        raise ValueError("Invalid reference grasp position")
    result = dict(convergence, distance_m=distance)
    if result["converged"] and distance > tolerance:
        result.update(position_warning=True)
    return result


class GraspConvergence:
    """Measure stillness from feedback only. Targets and predictions are diagnostics."""
    def __init__(self, rules, target, fps):
        self.target = tuple(target) if target is not None else None
        self.translation = rules["prediction_translation_m"]
        self.radius = rules["settled_radius_m"] if self.target is not None else None
        self.spread = rules["settled_spread_m"]
        duration = rules["settled_seconds"]
        limits = (self.translation, self.spread, duration, fps)
        if self.radius is not None:
            limits += (self.radius,)
        if not all(isfinite(x) and x > 0 for x in limits):
            raise ValueError("Invalid grasp convergence thresholds")
        if self.target is not None and (len(self.target) != 3 or not all(map(isfinite, self.target))):
            raise ValueError("Invalid grasp target")
        # Frobenius distance between two rotation matrices with a 1 degree relative rotation.
        self.rotation_spread = 2 * sqrt(2) * sin(radians(1) / 2)
        self.dwell_ns = round(duration * 1e9)
        self.gap_ns = round(2e9 / fps)
        self.last_ns = None
        self.samples = []

    def observe(self, stamp, xyz, *, rotation=None):
        if len(xyz) != 3 or not all(map(isfinite, xyz)):
            raise ValueError("Invalid measured palm")
        if self.last_ns is not None:
            if stamp <= self.last_ns:
                raise ValueError("Grasp measurements must advance")
            if stamp - self.last_ns > self.gap_ns:
                self.samples.clear()
        self.last_ns = stamp
        distance = dist(xyz, self.target) if self.target is not None else None
        orientation = None if rotation is None else tuple(v for row in rotation for v in row)
        if orientation is not None and (len(orientation) != 9 or not all(map(isfinite, orientation))):
            raise ValueError("Invalid measured palm rotation")
        # Keep a consecutive cluster with bounded pairwise spread, including pure turns.
        for i in range(len(self.samples)-1, -1, -1):
            _, point, previous = self.samples[i]
            if (dist(point, xyz) > self.spread or (orientation is None) != (previous is None)
                    or (orientation is not None and dist(previous, orientation) > self.rotation_spread)):
                del self.samples[:i+1]
                break
        self.samples.append((stamp, tuple(xyz), orientation))
        while len(self.samples) > 3 and stamp-self.samples[1][0] >= self.dwell_ns:
            del self.samples[0]
        return distance

    def update(self, stamp, xyz, first_waypoint=(0., 0., 0.), *, path_extent_m=None, rotation=None):
        if len(first_waypoint) not in (3, 6) or not all(map(isfinite, first_waypoint)):
            raise ValueError("Invalid predicted command")
        if path_extent_m is not None and (not isfinite(path_extent_m) or path_extent_m < 0):
            raise ValueError("Invalid predicted path extent")
        distance = self.observe(stamp, xyz, rotation=rotation)
        translation = dist(first_waypoint[:3], (0, 0, 0))
        count = len(self.samples)
        elapsed = stamp - self.samples[0][0] if count else 0
        return dict(translation_m=translation, distance_m=distance, samples=count, dwell_ns=elapsed,
                    converged=count >= 3 and elapsed >= self.dwell_ns)
