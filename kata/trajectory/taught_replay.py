"""Play a complete teaching episode with frame-indexed handoffs to grasp policies."""
import time

import numpy as np
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF

from kata import taught
from kata.grasp_geometry import first_entry, grasp_windows
from kata.modules import read, step_dir, write
from kata.motion_client import RemoteMotion
from .artifacts import boundary_result, digest, read_arrays, save_arrays


def prepare(job, config):
    info = taught.bundle(config)
    recording = taught.asset(config, "trajectory.npz")
    commands, times = recording["commands"], recording["time_s"]
    if (recording["names"].tolist() != list(KAINA_COMMAND_NAMES) or commands.shape != (len(times), 38)
            or len(times) != info["frames"] or not np.array_equal(times, np.arange(len(times))/info["fps"])):
        raise ValueError("Unexpected teaching joint order, shape or clock")
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    palms = np.stack([solver.forward(q) for q in commands])
    windows = grasp_windows(config, taught.ROOT)
    previous = -1
    for spec in sorted(windows.values(), key=lambda s: s["start_frame"]):
        if not previous < spec["start_frame"] < spec["end_frame"] < len(times)-1:
            raise ValueError("Grasp windows overlap or exceed the recording")
        previous = spec["end_frame"]
        if "grasp_control" in config:
            hand = ("right", "left").index(spec["side"])
            start = spec["approach_frame"]
            path = palms[start:spec["end_frame"]+1, hand, :3, 3]
            entry = start + first_entry(path, spec["grasp_xyz_m"], config["grasp_control"]["entry_radius_m"])
            if entry != spec["start_frame"]:
                raise ValueError("Planned replay and imported grasp approach disagree")
    directory = step_dir(job) / "plan"
    directory.mkdir()
    checksum = save_arrays(directory / "trajectory.npz", commands=commands, time_s=times, ee_root_poses=palms)
    report = dict(reference_sha256=config["reference"]["bundle_sha256"], trajectory_sha256=checksum,
                  urdf_sha256=digest(V4_URDF), joint_contract_sha256=digest(MODEL_SOURCE),
                  mode=job["mode"], ee_frame=config["ee_frame"], planned_at_ns=time.time_ns())
    write(directory / "plan.json", report)
    return dict(session=info["session"], episode=info["episode"], frames=len(times),
                duration_s=float(times[-1]), outputs={"plan":job["step"]})


def load(job, config):
    directory = step_dir(job, "plan") / "plan"
    report = read(directory / "plan.json")
    if (report["reference_sha256"] != config["reference"]["bundle_sha256"] or report["mode"] != job["mode"]
            or report["ee_frame"] != config["ee_frame"] or report["urdf_sha256"] != digest(V4_URDF)
            or report["joint_contract_sha256"] != digest(MODEL_SOURCE)):
        raise ValueError("Teaching plan belongs to another recording, mode or robot model")
    data = read_arrays(directory / "trajectory.npz", report["trajectory_sha256"])
    return report, data["commands"], data["time_s"], data["ee_root_poses"]


def start_command(job, frame):
    receipt = job["inputs"]["last_motion_receipt"]
    if receipt["frame"] != frame:
        raise ValueError("Reference and DP handoff frames differ")
    return np.asarray(receipt["command"], dtype=float)


def rejoin_section(commands, last_command, frames):
    section = commands.copy()
    count = min(len(section), frames+1)
    t = np.linspace(0, 1, count)
    section[:count] += (1-t*t*(3-2*t))[:, None] * (last_command-section[0])
    section[0] = last_command
    return section


def replay(job, config, stop):
    _, commands, times, _ = load(job, config)
    args = job["args"]
    if "first_frame" in args or "last_frame" in args:
        if set(args) != {"first_frame","last_frame"}:
            raise ValueError("A planned reference section requires both frame bounds")
        first, last = args["first_frame"], args["last_frame"]
        if type(first) != int or type(last) != int or not 0 <= first < last < len(times):
            raise ValueError("Planned reference section is outside the teaching")
    else:
        grasps = grasp_windows(config, taught.ROOT)
        first = grasps[args["after"]]["end_frame"] if "after" in args else 0
        last = grasps[args["until"]]["start_frame"] if "until" in args else len(times)-1
        if first >= last or any(first < s["end_frame"] and s["start_frame"] < last for s in grasps.values()):
            raise ValueError("A reference section cannot replay a DP interval")
    section = rejoin_section(commands[first:last+1], start_command(job, first), config["rejoin_frames"])
    motion = RemoteMotion.for_skill(job, stop)
    motion.segment("taught_reference", section, times[first:last+1], first_frame=first)
    return boundary_result(job, motion, first, last, "last_motion")
