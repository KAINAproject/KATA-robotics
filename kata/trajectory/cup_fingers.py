"""Cup pickup finger sequence shared by the two live tea tasks."""
from pathlib import Path

import numpy as np
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.reference_replay.pick_place_hybrid import load_reference, timing
from policies.reference_replay.planner import load_config
from policies.reference_replay.segments import smoothstep

from .cup_wrist import RIGHT_FINGERS


def right_grasp_reference(source):
    profile = source["profile"]
    if Path(profile).name != profile:
        raise ValueError("Invalid cup finger reference profile")
    config = load_config(Path("/kata/library/profiles") / (profile + ".json"))
    if config["reference"]["bundle_sha256"] != source["bundle_sha256"]:
        raise ValueError("Cup finger recording differs from the selected teaching")
    reference = load_reference(config)
    pick, = [p for p in reference.phases if p.side == "right" and p.stage == "pick"]
    return reference.joints[pick.commit:pick.hold_until+1, RIGHT_FINGERS], [pick.commit, pick.hold_until]


def move_thumb(motion, config, label, start, joints, angles, frames):
    weight = smoothstep(np.linspace(0., 1., frames + 1))[:, None]
    commands = np.repeat(start[None], len(weight), axis=0)
    commands[:, joints] += weight * (angles - start[joints])
    commands[-1, joints] = angles
    motion.segment(label, commands, timing(config, commands))


def wait_for_fingers(motion, settings, joints, angles, tolerance, label, *, after_ns=None):
    from kata.commands import joints_stationary
    from kata.detection import ObservationUnavailable
    from . import preview
    from .kettle_return import fresh_feedback, settle_settings
    samples = []
    limits = np.broadcast_to(tolerance, (len(joints),))
    for q, stamp in fresh_feedback(motion, settle_settings(motion, settings), after=after_ns):
        measured = q[joints]
        if joints_stationary(samples, stamp, measured, seconds=.3, spread_rad=np.deg2rad(1),
                             hz=settings["command_hz"]):
            motion.check()
            checks = [(KAINA_COMMAND_NAMES[i], np.degrees(abs(error)), np.degrees(limit), "°")
                      for i, error, limit in zip(joints, measured-angles, limits, strict=True)]
            preview.residual_warning(motion, stamp, label, *checks)
            return q, stamp
    raise ObservationUnavailable(f"{label}の静止を新しい関節実測で確認できませんでした")


def wait_for_thumb(motion, settings, joints, angles, tolerance, label, *, after_ns=None):
    return wait_for_fingers(motion, settings, joints, angles, tolerance, label, after_ns=after_ns)


def flex_thumb_before_grasp(motion, config, side, commands, commit, hold_until):
    joints = [KAINA_COMMAND_NAMES.index(f"{side}_thumb_{name}") for name in ("mpf", "cm")]
    thumb_joints = joints.copy()
    if side == "right":
        joints.extend(KAINA_COMMAND_NAMES.index(f"right_index_{name}") for name in ("mp", "pip"))
    angles = commands[hold_until, joints]
    start = commands[commit].copy()
    if not np.array_equal(start[joints], angles):
        move_thumb(motion, config, side + "_thumb_mpf_close", start, joints, angles, hold_until - commit)
        commands[commit] = motion.last_command

    hand = "右手" if side == "right" else "左手"
    wait_for_thumb(motion, config["execution"], thumb_joints, commands[hold_until, thumb_joints], np.deg2rad(5),
                   f"{hand}の親指MPF・CM")
    commands[commit + 1:hold_until, joints] = angles


def prepare_grasp_fingers(motion, config, side, commands, commit, hold_until, finger_joints, *, thumb_first):
    start = commands[commit, finger_joints].copy()
    weight = smoothstep(np.arange(1, hold_until - commit) / (hold_until - commit))[:, None]
    rows = slice(commit + 1, hold_until)
    commands[rows, finger_joints] = (1 - weight) * start + weight * commands[rows, finger_joints]
    if thumb_first:
        flex_thumb_before_grasp(motion, config, side, commands, commit, hold_until)


def close_right_cup(motion, config, start, fingers):
    """Replay the source grasp from the DP receipt with both arms at their current command."""
    commands = np.tile(start, (len(fingers), 1))
    commands[1:, RIGHT_FINGERS] = fingers[1:]
    prepare_grasp_fingers(motion, config, "right", commands, 0, len(commands)-1, RIGHT_FINGERS, thumb_first=True)
    motion.segment("right_cup_fingers_close", commands, timing(config, commands))
    return np.asarray(motion.last_receipt["command"])
