"""Track the measured left palm height while carrying the kettle from and back to its stand."""
import numpy as np
from policies.reference_replay.pinocchio_ik import IKFrames, TablePinocchioIK
from policies.reference_replay.segments import smoothstep

from kata.detection import ObservationUnavailable
from kata.grasp_geometry import GraspConvergence
from . import artifacts, catchreal_fingers, preview, recovery
from .artifacts import boundary_result
from .kettle_return import LEFT_ARM, fresh_feedback, measured_placement, pickup_sample, settle_settings
from .taught_replay import recording_path

MAX_HEIGHT_CORRECTION_STEP_M = .025


def raised_pose(solver, row, pose, height, *, checks=None, frame=None):
    if height == 0.:
        return row
    goal = pose.copy()
    goal[2, 3] += height
    if checks is not None:
        return checks.solve(frame, goal, row, row, 1, position_tolerance_m=.0005)
    return solver.solve(goal, row, row, 1, position_tolerance_m=.0005)[0]


def height_sample(motion, config, solver, *, settle=False):
    def read(cutoff):
        return _height_window(motion, config, solver, settle, cutoff)

    return recovery.read_again(getattr(motion, "job", None), "Y03", "やかんを持つ左手先の高さ",
                               read, motion=motion, failures=(recovery.MissingSample,))


def _height_window(motion, config, solver, settle, cutoff):
    stable = GraspConvergence(config["grasp_control"], None, config["execution"]["command_hz"])
    # Allow one extra feedback window without replaying the preceding segment.
    after = max(motion.last_receipt["sent_ns"], cutoff)
    execution = config["execution"]
    if settle:
        execution = settle_settings(motion, execution)
    for _ in range(1 if cutoff else 2):
        for joints, stamp in fresh_feedback(motion, execution, after=after):
            after = stamp
            pose = solver.forward(joints)[1]
            if not settle or stable.update(stamp, pose[:3, 3], rotation=pose[:3, :3])["converged"]:
                return float(pose[2, 3]), stamp
    raise recovery.MissingSample("左手先の新しい高さ実測を確認できません")


def confirm_pour_height(motion, config, solver, row, pose, clearance, bias, limit, trace):
    """Hold above the tea bowl until the measured height settles before the deep tilt."""
    target = pose[2, 3] + clearance
    tolerance = config["kettle_return"]["position_tolerance_m"]
    actual, stamp = height_sample(motion, config, solver, settle=True)
    warning = preview.residual_warning(motion, stamp, "やかんを注ぐ前の左掌",
                                       ("高さの差", (target-actual)*1000, tolerance*1000, "mm"))
    trace.append(dict(phase="before_pour", observed_ns=stamp, target_z_m=target, measured_z_m=actual,
                      correction_m=bias, warning=warning))
    return bias


def play_carry(job, config, source, commands, times, first, last, start, motion):
    rule = source["kettle_carry_height"]
    lift, tip, returning, seat, end = (rule[k] for k in
        ("lift_frame", "before_pour_frame", "return_frame", "seated_frame", "last_frame"))
    clearance, limit, period = (rule[k] for k in
        ("extra_clearance_m", "max_tracking_correction_m", "update_interval_s"))
    transition = rule["height_transition_s"]
    if (not lift < tip < returning < seat < end or not 0 <= clearance <= .15
            or not 0 < limit < .15 or not .1 <= period <= 1. or not transition > 0):
        raise ValueError("やかんの持ち上げ区間または高さ補正の設定が無効です")
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    use_pickup = rule.get("return_to_current_pickup") and job["mode"] == "live"
    if first == lift:
        if use_pickup:
            sample = pickup_sample(job, config, motion, job["inputs"]["last_motion_receipt"]["sent_ns"])
            pickup_arm = np.asarray(sample[0])[LEFT_ARM]
        bias = next_bias = 0.
        base_start = start
    else:
        carry = job["inputs"]["kettle_carry_height"]
        if (carry["run_id"] != job["run_id"] or carry["frame"] != first or
                carry["sent_ns"] != job["inputs"]["last_motion_receipt"]["sent_ns"]):
            raise ObservationUnavailable("やかんを運んだ左手先の高さ補正を今回の返却へ引き継げません")
        bias, next_bias = carry["bias_m"], carry["next_bias_m"]
        # The incoming command already includes the load correction. Use the original pose as its reference.
        base_start = commands[first]
    path, clock, knots = recording_path(source, commands, times, first, commands[first:last+1],
                                        base_start, config["rejoin_frames"])
    active_end = min(seat, last) - first
    recording = config.get("kettle_dp3", {}).get("finger_recording")
    if (job["mode"] == "live" and recording and not getattr(job, "uses_startup_scene", False)
            and np.allclose(start[26:38], catchreal_fingers.finger_commands(recording, "kettle")[-1], atol=1e-6)):
        # The carry and return recordings contain a different measured grip.
        # Keep the incoming command until seated, then blend back before opening.
        held = start[26:38]
        stop = knots[active_end]
        if first + active_end < last:
            weight = smoothstep((clock[stop:] - clock[stop]) / min(transition, clock[-1] - clock[stop]))
            path[stop:, 26:38] = (1. - weight[:, None]) * held + weight[:, None] * path[stop:, 26:38]
        path[:stop+1, 26:38] = held
    if use_pickup and first == returning:
        pickup_arm = np.asarray(carry.get("pickup_arm_rad"), dtype=float)
        if pickup_arm.shape != (len(LEFT_ARM),) or not np.isfinite(pickup_arm).all():
            raise ObservationUnavailable("今回のやかんの把持姿勢を返却へ引き継げません")
        seated = knots[active_end]
        offset = pickup_arm - path[seated, LEFT_ARM]
        # Blend in before seating and keep the offset during finger release.
        weight = smoothstep((clock - clock[0]) / (clock[seated] - clock[0]))
        weight *= smoothstep((clock[-1] - clock) / min(transition, clock[-1] - clock[seated]))
        path[:, LEFT_ARM] += weight[:, None] * offset
        path[seated, LEFT_ARM] = pickup_arm
    active_clock = clock[:knots[active_end]+1]
    poses = np.stack([solver.forward(q)[1] for q in path[:len(active_clock)]])
    frames = first + np.interp(active_clock, clock[knots], np.arange(len(knots))).round().astype(int)
    # Ramp the additional height on the recording clock. Gravity compensation must also
    # fade continuously before seating, even if the raw measured Z jitters near contact.
    if first == lift:
        if transition > clock[knots[tip-first]] - clock[0]:
            raise ValueError("やかんを傾けるまでに指定の高さへ上げられません")
        weight = smoothstep((active_clock - active_clock[0]) / transition)
    else:
        if transition > active_clock[-1] - active_clock[0]:
            raise ValueError("やかんを台に置くまでに高さ補正を戻せません")
        weight = smoothstep((active_clock[-1] - active_clock) / transition)
    trace = []
    report = dict(extra_clearance_m=clearance, observations=trace)
    log = artifacts.step_dir(job) / "kettle-height.json"
    prev, sent = 0, start
    for frame in range(1, active_end + 1):
        lo, hi = knots[[prev, frame]]
        duration = clock[hi] - clock[lo]
        if duration < period and first+frame != tip and frame != active_end:
            continue
        ramp = smoothstep((clock[lo:hi+1] - clock[lo]) / duration)
        dz = weight[lo:hi+1] * (clearance + bias + ramp * (next_bias-bias))
        rows = path[lo:hi+1].copy()
        rows[0] = sent
        checks = IKFrames(solver)
        for i in range(1, len(rows)):
            rows[i] = raised_pose(solver, rows[i], poses[lo+i], dz[i], checks=checks, frame=frames[lo+i])
        checks.finish()
        motion.segment("kettle_carry_height", rows, clock[lo:hi+1], first_frame=first+prev,
                       preview_indices=knots[prev:frame+1]-lo)
        bias = next_bias
        target = poses[hi, 2, 3] + weight[hi]*clearance
        actual, stamp = height_sample(motion, config, solver)
        trace.append(dict(frame=first+frame, observed_ns=stamp, target_z_m=target, measured_z_m=actual,
                          correction_m=float(weight[hi]*bias)))
        # Integrate the observed error only while raised. Limit how fast compensation can accumulate.
        change = np.clip(.7 * (target-actual) * weight[hi], -.05*duration, .05*duration)
        next_bias = float(np.clip(bias + change, 0., limit))
        try:
            if first+frame == tip:
                bias = next_bias = confirm_pour_height(motion, config, solver, path[hi], poses[hi],
                                                       weight[hi]*clearance, bias, limit, trace)
        finally:
            artifacts.write(log, report)
        sent = np.asarray(motion.last_receipt["command"])
        prev = frame
    if first+active_end < last:
        lo = knots[active_end]
        if use_pickup:
            target = solver.forward(path[lo])[1]
            sample = measured_placement(motion, solver, config, target, target[:3, 3], np.zeros(3), 0.,
                                        tolerance=rule.get("release_tolerance"))
            if not sample["ready"]:
                raise ObservationUnavailable("やかんを放す前に実測の静止を確認できませんでした")
            report["release_warning"] = sample.get("warning", False)
            report["pickup_position_error_m"] = sample["error"]
        motion.segment("taught_reference", path[lo:], clock[lo:], first_frame=seat, preview_indices=knots[active_end:]-lo)
    result = boundary_result(job, motion, first, last, "last_motion")
    if last == returning:
        result["outputs"]["kettle_carry_height"] = dict(run_id=job["run_id"], frame=last,
            sent_ns=motion.last_receipt["sent_ns"], bias_m=bias, next_bias_m=next_bias)
        if use_pickup:
            result["outputs"]["kettle_carry_height"]["pickup_arm_rad"] = pickup_arm.tolist()
    result["kettle_carry_height"] = report
    return result
