"""Return the upright kettle to its pickup pose in one approach and one descent."""
from time import monotonic, monotonic_ns

import numpy as np
from scipy.spatial.transform import Rotation

from policies.reference_replay.pick_place_phases import FINGER_JOINTS, interpolate_pose
from policies.reference_replay.pinocchio_ik import ARM_INDICES, IKFrames, TablePinocchioIK
from policies.reference_replay.segments import smoothstep
from . import preview, recovery
from kata import taught
from kata.detection import ObservationUnavailable
from kata.grasp_geometry import GraspConvergence, grasp_window


LEFT_ARM = ARM_INDICES[1]
LEFT_FINGERS = FINGER_JOINTS.reshape(2, -1)[1]


def live_settle(motion, settings):
    """Keep sampling real joints until measured motion stops or the operator cancels."""
    return (getattr(motion, "job", {}).get("mode") == "live"
            and not hasattr(type(motion), "model_feedback")
            and settings.get("settle_seconds", 0) > 0)


def settle_settings(motion, settings):
    return dict(settings, continuous=live_settle(motion, settings))


def fresh_feedback(motion, settings, *, after=None, continuous=False):
    continuous = continuous or settings.get("continuous", False)
    sent = (motion.last_receipt or {}).get("sent_ns", 0)
    after = sent if after is None else max(after, sent)
    if hasattr(type(motion), "model_feedback"):
        yield from motion.model_feedback(settings, after)
        return
    deadline = monotonic() + settings["settle_seconds"]
    while continuous or monotonic() < deadline:
        motion.check()
        joints, stamp = motion.feedback_sample()
        if stamp > after and 0 <= monotonic_ns() - stamp <= settings["feedback_stale_seconds"] * 1e9:
            if np.shape(joints) != (38,) or not np.isfinite(joints).all():
                raise ObservationUnavailable("関節実測が不正です")
            after = stamp
            yield np.asarray(joints), stamp
        elif continuous and monotonic_ns() - after > settings["feedback_stale_seconds"] * 1e9:
            raise ObservationUnavailable("静止待ち中に関節実測の更新が途切れました")
        motion.stop.wait(1 / settings["command_hz"])


def pickup_sample(job, config, motion, after):
    def read(cutoff):
        sample = next(fresh_feedback(motion, config["execution"], after=max(after, cutoff)), None)
        if sample is None:
            raise recovery.MissingSample("持ち上げ直前のやかんの把持姿勢を取得できません")
        return sample

    return recovery.read_again(job, "Y02", "持ち上げ前の左腕の把持姿勢", read, motion=motion,
                               failures=(recovery.MissingSample,))


def capture_pickup(job, config, motion, shot):
    """Capture the closed grip on the stand, before the first lifting command."""
    spec = taught.grasp_profile(config, "live")["grasps"]["kettle"]
    taught.object_offset(config, "kettle", spec, shot, job["run_id"])
    measured, stamp = pickup_sample(job, config, motion, motion.last_receipt["sent_ns"])
    return dict(run_id=job["run_id"], frame=config["ee_frame"], session_id=shot["session_id"],
                sequence=shot["sequence"], observed_ns=stamp,
                measured_arm_rad=measured[LEFT_ARM].tolist(),
                sent_arm_rad=np.asarray(motion.last_receipt["command"])[LEFT_ARM].tolist())


def pickup_reference(job, config, commands):
    spec = grasp_window(taught.grasp_profile(config, "live"), "kettle", taught.ROOT)
    inputs = job["inputs"]
    pickup, shot = inputs.get("kettle_pickup"), inputs.get("fixed_kettle")
    if pickup is not None or shot is not None:
        taught.object_offset(config, "kettle", spec, shot, job["run_id"])
        if (not pickup or pickup["run_id"] != job["run_id"] or pickup["frame"] != config["ee_frame"]
                or (pickup["session_id"], pickup["sequence"]) != (shot["session_id"], shot["sequence"])
                or not shot["monotonic_ns"] < pickup["observed_ns"] <= inputs["last_motion_receipt"]["sent_ns"]):
            raise ObservationUnavailable("今回取得したやかんの深度と持ち上げ前の把持姿勢が一致しません")
        sent, measured = np.asarray(pickup["sent_arm_rad"]), np.asarray(pickup["measured_arm_rad"])
        if sent.shape != (7,) or measured.shape != (7,) or not np.isfinite([sent, measured]).all():
            raise ValueError("やかん取得時の左腕姿勢が不正です")
        return sent, measured, np.asarray(shot["xyz_m"]), "current_pickup"

    # A placement-only run uses the last closed grip sampled on the stand in the teaching.
    frame = spec["recorded_until_frame"]
    if "trajectory_prefix" in config:
        arm = commands[frame, LEFT_ARM]
        center = np.asarray(spec["reference_object_xyz_m"]) + taught.nominal_kettle_offset(config)
        return arm, arm, center, "teaching_pickup"
    if "arm_reference" in spec:
        arm = commands[frame, LEFT_ARM]
        return arm, arm, np.asarray(spec["reference_object_xyz_m"]), "teaching_pickup"
    wrist = taught.arrays(spec["wrist_path"], spec["wrist_sha256"])
    stamp = taught.bundle(config)["origin_ns"] + round(frame * 1e9 / config["reference"]["fps"])
    nearest = np.argmin(abs(wrist["stamps"] - stamp))
    measured = wrist["joints"][nearest, LEFT_ARM]
    sent = commands[frame, LEFT_ARM] if job["mode"] == "live" else measured
    return sent, measured, np.asarray(spec["reference_object_xyz_m"]), "teaching_pickup"


def taught_return_arm(section, stages, cuts, first, above, seated_arm, *, end_arm=None):
    """Fit the recorded left arm to the actual pickup while keeping the release interlock."""
    source_frames = np.array([0, *(stages[key] - first for key in ("approach", "seated", "released")), len(section)-1])
    if not np.issubdtype(source_frames.dtype, np.integer) or np.any(np.diff(source_frames) <= 0):
        raise ValueError("Kettle arm placement frames must lie in the placement section")
    teaching = section[:, LEFT_ARM]
    frame_axis = np.arange(len(teaching))
    anchors = np.stack([teaching[0], above, seated_arm, seated_arm, above if end_arm is None else end_arm])
    corrections = anchors - teaching[source_frames]
    result = np.empty_like(teaching)
    for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        t = smoothstep(np.linspace(0., 1., hi-lo+1))
        frames = source_frames[i] + t * (source_frames[i+1] - source_frames[i])
        sampled = np.column_stack([np.interp(frames, frame_axis, joint) for joint in teaching.T])
        result[lo:hi+1] = sampled + (1-t[:, None])*corrections[i] + t[:, None]*corrections[i+1]
    result[cuts] = anchors
    return result


def fit_finger_release(teaching, closed):
    """Use each finger's recorded opening progress from the current grip to the taught release."""
    span = teaching[-1] - teaching[0]
    phase = np.linspace(0., 1., len(teaching))[:, None]
    progress = np.broadcast_to(phase, teaching.shape).copy()
    np.divide(teaching - teaching[0], span, out=progress, where=np.abs(span) >= np.deg2rad(2))
    fingers = closed + np.clip(progress, 0., 1.) * (teaching[-1] - closed)
    fingers[[0, -1]] = [closed, teaching[-1]]
    return fingers


def placement_trajectory(section, sent_arm, solver, settings, *, return_frames=None, taught_phase_seconds=None,
                         landmarks=None):
    """Keep the teaching's other hand and share each phase boundary with its successor."""
    follow_teaching = taught_phase_seconds is not None
    rows = section.copy()
    start, pickup = rows[0].copy(), rows[0].copy()
    first_frame = settings.get("first_frame", 0)
    checks = IKFrames(solver)
    pickup[LEFT_ARM] = sent_arm
    origin, target = solver.forward(start)[1], solver.forward(pickup)[1]
    offset = np.asarray(settings.get("seat_offset_m", (0., 0., 0.)), dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Invalid kettle seat offset")
    if np.any(offset):
        target[:3, 3] += offset
        pickup = checks.solve((return_frames or {}).get("seated", first_frame), target, pickup, pickup, 1)
        sent_arm = pickup[LEFT_ARM]
    clearance = settings["clearance_m"]
    above = target.copy()
    above[2, 3] += clearance
    above_seed = pickup
    if follow_teaching:
        if not return_frames:
            raise ValueError("Taught kettle placement requires frame boundaries")
        source_hover, source_seat = (return_frames[k] - settings["first_frame"] for k in ("approach", "seated"))
        nominal_above = solver.forward(section[source_hover])[1]
        nominal_seat = solver.forward(section[source_seat])[1]
        # Align the recorded descent to the current seat in both position and wrist orientation.
        above = target @ np.linalg.solve(nominal_seat, nominal_above)
        clearance = max(clearance, above[2, 3] - target[2, 3])
        above[2, 3] = target[2, 3] + clearance
        above_seed = section[source_hover].copy()
        above_seed[LEFT_ARM] += sent_arm - section[source_seat, LEFT_ARM]
    waypoints = settings.get("transfer_waypoints", ())
    progress = np.array([0, *(point["progress"] for point in waypoints), 100])
    fractions = progress / 100.
    positions = origin[:3, 3] + smoothstep(fractions)[:, None] * (above[:3, 3] - origin[:3, 3])
    if waypoints:
        positions[1:-1] += np.array([point["offset_m"] for point in waypoints])
    transfer_distance = np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1) / np.diff(fractions))
    angle = Rotation.from_matrix(origin[:3, :3].T @ above[:3, :3]).magnitude()
    # Quintic interpolation has a peak velocity of 1.875 times its mean.
    transfer = 1.875 * max(transfer_distance / settings["transfer_speed_m_s"],
                            angle / settings["rotation_speed_rad_s"])
    vertical = 1.875 * clearance / settings["vertical_speed_m_s"]
    durations = np.array([max(transfer, .1), vertical, settings["release_seconds"], vertical])
    if follow_teaching:
        taught_times = np.array([taught_phase_seconds[k] for k in ("transfer", "descent", "release", "retreat")])
        if not np.isfinite(taught_times).all() or np.min(taught_times) <= 0:
            raise ValueError("Taught kettle placement requires positive timings")
        durations = np.maximum(durations, taught_times)
    if not np.isfinite(durations).all() or np.min(durations) <= 0:
        raise ValueError("Invalid kettle placement timing")
    ends = np.r_[0., durations.cumsum()]
    cuts = np.rint((len(rows)-1) * ends / ends[-1]).astype(int)
    if np.any(np.diff(cuts) < 1):
        raise ValueError("Too few teaching frames for kettle placement")
    _, hover, seated, opened, end = cuts
    transfer_frames = np.rint(fractions * hover).astype(int)
    if waypoints and np.any(np.diff(transfer_frames) < 1):
        raise ValueError("搬送区間のフレームに経由点を割り当てられません")
    if landmarks is not None:
        landmarks.update(hover=int(hover), opened=int(opened), waypoints=[
            dict(progress=int(p), frame=int(i)) for p, i in zip(progress[1:-1], transfer_frames[1:-1], strict=True)])
    times = np.interp(np.arange(len(rows)), cuts, ends)
    if waypoints:
        times[:hover+1] = np.interp(np.arange(hover+1), transfer_frames, fractions * ends[1])
    rows[:opened+1, LEFT_FINGERS] = start[LEFT_FINGERS]
    if follow_teaching:
        frames = np.arange(len(section))
        source = [return_frames[k] - settings["first_frame"] for k in ("seated", "released")]
        samples = np.interp(frames[seated:], [seated, opened, end], [*source, frames[-1]])
        fingers = np.column_stack([np.interp(samples, frames, joint) for joint in section[:, LEFT_FINGERS].T])
        release_frames = opened - seated + 1
        rows[seated:opened+1, LEFT_FINGERS] = fit_finger_release(fingers[:release_frames], start[LEFT_FINGERS])
        rows[opened:, LEFT_FINGERS] = fingers[release_frames-1:]
    else:
        opening = smoothstep(np.linspace(0., 1., opened-seated+1))[:, None]
        rows[seated:opened+1, LEFT_FINGERS] += opening * (section[-1, LEFT_FINGERS] - start[LEFT_FINGERS])
        rows[opened:, LEFT_FINGERS] = section[-1, LEFT_FINGERS]
    rows[seated:opened+1, LEFT_ARM] = sent_arm
    recorded_arm = None
    if return_frames is not None:
        above_command = checks.solve(first_frame + hover, above, above_seed, above_seed, 1)
        recorded_arm = taught_return_arm(section, return_frames, cuts, settings["first_frame"],
                                         above_command[LEFT_ARM], sent_arm,
                                         end_arm=section[-1, LEFT_ARM] if follow_teaching else None)

    for lo, hi, pose_from, pose_to in ((0, hover, origin, above), (hover, seated, above, target),
                                       (opened, end, target, above)):
        if recorded_arm is not None and ((lo == 0 and not waypoints) or (lo > 0 and follow_teaching)):
            rows[lo:hi+1, LEFT_ARM] = recorded_arm[lo:hi+1]
            continue
        weights = smoothstep(np.linspace(0., 1., hi-lo+1))
        goals = interpolate_pose(pose_from, pose_to, weights)
        if lo == 0 and waypoints:
            for i, (first, last) in enumerate(zip(transfer_frames[:-1], transfer_frames[1:], strict=True)):
                t = smoothstep(np.linspace(0., 1., last-first+1))[:, None]
                goals[first:last+1, :3, 3] = positions[i] + t * (positions[i+1] - positions[i])
        for i, weight, goal in zip(range(lo, hi+1), weights, goals, strict=True):
            reference = pickup.copy()
            if recorded_arm is not None:
                reference[LEFT_ARM] = recorded_arm[i]
            elif lo == 0:
                reference[LEFT_ARM] = start[LEFT_ARM] + weight * (sent_arm - start[LEFT_ARM])
            # A common seat seed keeps the final descent vertical while IK follows the taught arm posture.
            seed = pickup if recorded_arm is not None and lo != 0 else reference
            solved = checks.solve(first_frame+i, goal, reference, seed, 1)
            rows[i, LEFT_ARM] = solved[LEFT_ARM]
    checks.finish()
    rows[0] = start
    return rows, times, int(seated)


def measured_placement(motion, solver, config, pickup_pose, center, body_in_palm, correction_limit, *, tolerance=None):
    settings = config["kettle_return"] if tolerance is None else tolerance
    tolerance = settings["position_tolerance_m"]
    rules = dict(config["grasp_control"], settled_radius_m=tolerance)
    gate = GraspConvergence(rules, center, config["execution"]["command_hz"])
    for joints, stamp in fresh_feedback(motion, settle_settings(motion, config["execution"])):
        actual = solver.forward(joints)[1]
        xyz = actual[:3, 3] + actual[:3, :3] @ body_in_palm
        tilt = float(Rotation.from_matrix(actual[:3, :3].T @ pickup_pose[:3, :3]).magnitude())
        check = gate.update(stamp, xyz, rotation=actual[:3, :3])
        error = check["distance_m"]
        preview.convergence(motion, stamp, error, tolerance, final=check["converged"], metric="やかん中心誤差")
        if check["converged"]:
            motion.check()
            warning = preview.residual_warning(motion, stamp, "やかん返却",
                ("本体中心の差", error*1000, tolerance*1000, "mm"),
                ("姿勢差", tilt, settings["rotation_tolerance_rad"], "rad"))
            return dict(xyz=xyz, stamp=stamp, error=error, tilt=tilt, dwell_ns=check["dwell_ns"],
                        ready=True, warning=warning, palm=actual.copy())
    raise ObservationUnavailable("やかんを置く指令の後に新しい関節実測で静止を確認できませんでした")


def limited_times(rows, times, speed):
    if speed is None:
        return times - times[0]
    intervals = np.maximum(np.diff(times), np.max(abs(np.diff(rows, axis=0)), axis=1) / speed)
    return np.r_[0., np.cumsum(intervals)]


def reference_placement_timing(section, first, reference):
    frames = np.asarray(reference["frames"])
    durations = np.asarray(reference["seconds"], dtype=float)
    seated = reference["seated_frame"] - first
    opened = reference["released_frame"] - first
    if (frames.ndim != 1 or len(frames) < 2 or not np.issubdtype(frames.dtype, np.integer)
            or durations.shape != (len(frames)-1,) or np.any(np.diff(frames) <= 0)
            or (frames[0], frames[-1]) != (first, first + len(section)-1)
            or not np.isfinite(durations).all() or np.any(durations <= 0)
            or not 0 < seated < opened < len(section)-1):
        raise ValueError("Invalid kettle reference playback timing")
    times = np.interp(first + np.arange(len(section)), frames, np.r_[0., np.cumsum(durations)])
    return times, seated, opened


def place_kettle(job, config, commands, section, motion):
    settings = config["kettle_return"]
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    sent, measured, center, source = pickup_reference(job, config, commands)
    pickup = section[0].copy()
    pickup[LEFT_ARM] = measured
    pose = solver.forward(pickup)[1]
    body_in_palm = pose[:3, :3].T @ (center - pose[:3, 3])
    reference = config["grasps"]["kettle"].get("arm_reference", {})
    return_frames = reference.get("return_frames")
    phase_seconds = None
    reference_playback = None
    prefix = config.get("trajectory_prefix", {})
    arm_speed_scale = prefix.get("kettle_return_arm_speed_scale", 1.)
    if type(arm_speed_scale) not in (int, float) or not np.isfinite(arm_speed_scale) or arm_speed_scale <= 0:
        raise ValueError("Invalid kettle return arm speed scale")
    if prefix:
        _, info = taught.prefix_manifest(config)
        return_frames = info.get("kettle_return_frames")
        phase_seconds = info.get("kettle_return_phase_seconds")
        reference_playback = info.get("kettle_return_reference")
    first = settings["first_frame"]
    if reference_playback is not None:
        rows = section.copy()
        times, seated, opened = reference_placement_timing(rows, first, reference_playback)
        pose = solver.forward(rows[seated])[1]
        center = pose[:3, 3] + pose[:3, :3] @ body_in_palm
        source = "teaching_reference"
    else:
        landmarks = {}
        rows, times, seated = placement_trajectory(section, sent, solver, settings,
                                                  return_frames=return_frames, taught_phase_seconds=phase_seconds,
                                                  landmarks=landmarks)
        opened = landmarks["opened"]
    speed = config["execution"]["max_speed_rad_s"]
    lower_times = limited_times(rows[:seated+1], times[:seated+1] / arm_speed_scale, speed)
    motion.segment("kettle_return_lower", rows[:seated+1], lower_times, first_frame=first)
    sample = measured_placement(motion, solver, config, pose, center, body_in_palm, 0.)
    if not sample["ready"]:
        raise ObservationUnavailable("やかんを放す前に実測の静止を確認できませんでした")
    tail = rows[seated:]
    tail_times = times[seated:] - times[seated]
    opened -= seated
    opened_at = tail_times[opened]
    # Keep the seated finger release on its taught clock and retime the withdrawal.
    tail_times[opened+1:] = opened_at + (tail_times[opened+1:] - opened_at) / arm_speed_scale
    release_times = limited_times(tail, tail_times, speed)
    motion.segment("kettle_return_release", tail, release_times, first_frame=first+seated)
    return dict(source=source, target_body_xyz_m=center.tolist(), estimated_body_xyz_m=sample["xyz"].tolist(),
                release_error_m=sample["error"], release_rotation_error_rad=float(sample["tilt"]), release_observed_ns=sample["stamp"],
                warning=sample.get("warning", False), correction=None, motion_seconds=float(lower_times[-1] + release_times[-1]))
