"""Calculate a kettle placement preview using the same IK as replay."""
from base64 import b64encode
import json

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from kata import taught
from kata.detection import ObservationUnavailable
from kata.kettle_edit import MAX_OFFSET_MM, PROFILE, teaching_id, with_edit
from kata.modules import RUNS, read
from .kettle_return import LEFT_ARM, TablePinocchioIK, pickup_reference, placement_trajectory
from .taught_replay import rejoin_section


def robot_joints(values):
    joints = np.asarray(values, dtype=float)
    if joints.shape != (38,) or not np.isfinite(joints).all():
        raise ValueError("Invalid recorded joint sample")
    return joints


def stopped_feedback(directory, state, start_ns):
    cutoff = state["failure_monotonic_ns"]
    returned = []
    with (directory / "skill-calls.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if (row["step"] == state["step"] and row["skill"] == "read-joints"
                    and row["event"] == "return" and start_ns < row["monotonic_ns"] <= cutoff):
                returned.append(row["monotonic_ns"])
    if returned:
        cutoff = returned[-1]
    last = None
    with (directory / "robot-io.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            stamp = int(row["monotonic_ns"])
            if stamp > cutoff:
                break
            if stamp > start_ns and row["phase"] in ("kettle_return_lower", "kettle_return_align"):
                last = row
    if last is None:
        raise ValueError("No placement command in the stopped run")
    feedback = read(directory / "motion-feedback.json")
    stamp, measured = max((row for row in feedback if int(last["monotonic_ns"]) < row[0] <= cutoff),
                          key=lambda row: row[0])
    if cutoff - stamp > 100_000_000:
        raise ValueError("No fresh placement feedback in the stopped run")
    return robot_joints(last["command"]), robot_joints(measured)


def stopped_placement(config, commands, solver):
    settings = config["kettle_return"]
    first, last = settings["first_frame"], settings["last_frame"]
    teaching = teaching_id(config)
    candidates = []
    for path in RUNS.glob("*/state.json"):
        try:
            candidates.append((path.stat().st_mtime_ns, path))
        except FileNotFoundError:
            continue
    for _, path in sorted(candidates, reverse=True):
        try:
            state = read(path)
            message = state.get("message", "")
            if (state.get("state") != "error" or state.get("mode") != "live" or state.get("task") != PROFILE
                    or not any(reason in message for reason in ("取得時の姿勢に到達せず", "取得時の姿勢での安定を確認できず"))):
                continue
            directory = path.parent
            previous = read(directory / "profiles" / (PROFILE + ".json"))
            if teaching_id(previous) != teaching:
                continue
            request = read(directory / f"step-{state['step']}" / "request.json")
            args = request["args"]
            if (args.get("first_frame"), args.get("last_frame")) != (first, last):
                continue
            receipt = request["inputs"]["last_motion_receipt"]
            sent, pickup, center, _ = pickup_reference(request, previous, commands)
            final, measured = stopped_feedback(directory, state, receipt["sent_ns"])
            start = robot_joints(receipt["command"])
        except (FileNotFoundError, KeyError, TypeError, ValueError, ObservationUnavailable):
            continue

        grip = start.copy()
        grip[LEFT_ARM] = pickup
        pickup_pose = solver.forward(grip)[1]
        grip[LEFT_ARM] = sent
        nominal_xyz = solver.forward(grip)[1, :3, 3]
        measured_pose = solver.forward(measured)[1]
        last_xyz = solver.forward(final)[1, :3, 3]
        body_in_palm = pickup_pose[:3, :3].T @ (center - pickup_pose[:3, 3])
        actual_body = measured_pose[:3, 3] + measured_pose[:3, :3] @ body_in_palm
        error = center - actual_body
        suggestion = np.round(1000 * (last_xyz - nominal_xyz + error), 1)
        tilt = Rotation.from_matrix(measured_pose[:3, :3].T @ pickup_pose[:3, :3]).magnitude()
        incident = dict(run_id=state["run_id"], error_mm=float(np.linalg.norm(error) * 1000),
                        tilt_deg=float(np.degrees(tilt)), delta_mm=np.round(1000 * error, 1).tolist(),
                        suggested_offset_mm=suggestion.tolist() if np.linalg.norm(suggestion) <= MAX_OFFSET_MM else None)
        return start, sent, incident, error, last_xyz
    return None


def preview(config, draft):
    settings = config["kettle_return"]
    candidate = with_edit(config, draft)["kettle_return"]
    first, last = settings["first_frame"], settings["last_frame"]
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    recording = taught.trajectory(config)
    commands = recording["commands"]
    section = commands[first:last+1]
    return_frames = config["grasps"]["kettle"].get("arm_reference", {}).get("return_frames")
    teaching_arm, _, _, _ = pickup_reference({"inputs": {}, "mode": "live"}, config, commands)

    def path(rows, arm, limits):
        landmarks = {}
        trajectory = placement_trajectory(rows, arm, solver, limits, return_frames=return_frames, landmarks=landmarks)
        return trajectory, landmarks

    # Check the edited path both from the teaching and, when available, from the failure.
    teaching_draft = path(section, teaching_arm, candidate)
    stopped = stopped_placement(config, commands, solver)
    if stopped:
        start, sent_arm, incident, error, last_xyz = stopped
        section = rejoin_section(section, start, config["rejoin_frames"])
        draft_path = path(section, sent_arm, candidate)
    else:
        sent_arm, incident, draft_path = teaching_arm, None, teaching_draft

    def describe(path_result, *, robot=False):
        (rows, times, seated), landmarks = path_result
        links = [i for i, frame in enumerate(solver.model.frames) if frame.type == pin.FrameType.BODY]
        xyz = np.empty((len(rows), 3))
        transforms = []
        for i, row in enumerate(rows):
            xyz[i] = solver.forward(row)[1, :3, 3]
            if robot:
                transforms.append(np.stack([solver.data.oMf[index].homogeneous for index in links]))
        result = dict(times_s=times.round(4).tolist(), points_mm=(xyz * 1000).round(2).tolist(),
                      seated=seated, **landmarks)
        if robot:
            poses = np.asarray(transforms)
            rotations = Rotation.from_matrix(poses[..., :3, :3].reshape(-1, 3, 3)).as_quat()
            quaternion = rotations.reshape(len(rows), len(links), 4)
            packed = np.concatenate((poses[..., :3, 3], quaternion), axis=-1).astype("<f4")
            result["robot"] = dict(links=[solver.model.frames[i].name for i in links],
                                   positions_and_quaternions=b64encode(packed.tobytes()).decode("ascii"))
        return result

    if settings.get("replay_reference"):
        clock = recording["time_s"][first:last+1] - recording["time_s"][first]
        current = describe(((section, clock, None), {}))
    else:
        current = describe(path(section, sent_arm, settings))
    edited = describe(draft_path, robot=True)
    if incident:
        goal = np.asarray(edited["points_mm"][edited["seated"]]) / 1000.
        incident["estimated_error_after_edit_mm"] = float(1000 * np.linalg.norm(error - (goal - last_xyz)))
    reference = config["reference"]
    return dict(current=current, draft=edited, incident=incident,
                reference=dict(session=reference["session"], episode=reference["episode"],
                               first_frame=first, last_frame=last),
                tolerance_mm=1000 * settings["position_tolerance_m"])
