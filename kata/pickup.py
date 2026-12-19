"""Object-specific inputs for the separately callable right-hand approach policies."""
from pathlib import Path

from .modules import read


LIBRARY = Path(__file__).resolve().parents[1] / "library"


def pickup_spec(name):
    return read(LIBRARY / "references/pickup-approaches.json")[name]


def depth_geometry(spec):
    filename = "utensil-grasp-d435.json" if spec["target"] == "chasen" else "cup-grasp-d435.json"
    return LIBRARY / filename


def locate_pickup(frame, mount, geometry, spec):
    if spec["target"] == "chasen":
        from .utensil_depth import localize_utensil
        return localize_utensil(frame, mount, geometry["planning"], "chasen")
    from policies.reference_replay.pick_place_vision import localize_depth_cup
    planning = dict(geometry["planning"], cup_rim_height_m=spec["cup_rim_height_m"])
    poses, quality = localize_depth_cup(frame, mount, planning)
    return poses["right_cup"][:3, 3], quality["right_cup"]


def pickup_model(config, name, deployment=None, *, mode="recorded"):
    spec = pickup_spec(name)
    if deployment is None:
        deployment = read(LIBRARY / "references" / f"pickup-{name}.json")
        if mode == "live" and spec["target"] == "right-cup" and (pin := config.get("live_bowl_policy_sha256")):
            from .taught import bowl_policy
            policy = bowl_policy(pin)
            deployment = {**deployment, **policy["checkpoint"], **policy["pickups"][name]}
    if (deployment["skill"] != name or deployment["session"] != spec["session"]
            or deployment["target"] != spec["target"] or deployment["depth_rule"] != spec.get("cup_rim_height_m")
            or deployment["root_frame"] != config["ee_frame"]
            or any(deployment[k] != config[k] for k in ("camera_sha256", "encoder_sha256"))):
        raise ValueError("Pickup skill, recording, or calibration differs from training")
    target = spec["target"]
    cup = target == "right-cup"
    model = dict(policy="cup_path" if cup else "grasp_path", side="right", horizon=1, pickup_skill=name,
                 action_target=deployment["action_target"], observation_pose=deployment["observation_pose"],
                 checkpoint_file=deployment["checkpoint_file"], checkpoint_sha256=deployment["checkpoint_sha256"],
                 mask_sha256=deployment["mask_sha256"])
    model["bowl_position_source" if cup else "object_position_source"] = "fixed_depth"
    return dict(config, grasps={target: model}), deployment


def approach_orientation(deployment, center):
    import numpy as np
    from scipy.spatial.transform import Rotation
    reference = min(deployment["orientations"], key=lambda r: np.linalg.norm(np.subtract(r["center_m"], center)))
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(reference["quaternion_xyzw"]).as_matrix()
    return pose
