"""Reproduce the left EE pose relative to the waste bowl throughout the recorded tilt."""
from time import monotonic_ns

import numpy as np
from scipy.spatial.transform import Rotation
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.reference_replay.pinocchio_ik import ARM_INDICES, IKFrames, IKPathError, TablePinocchioIK
from policies.reference_replay.segments import smoothstep

from kata import taught
from kata.grasp_geometry import GraspConvergence
from kata.motion_client import RemoteMotion
from kata.detection import ObservationUnavailable
from . import artifacts, preview, recovery
from .artifacts import boundary_result
from .bowl_placement import MAX_PALM_CORRECTION_M, confirm_recorded_palm
from .kettle_carry import MAX_HEIGHT_CORRECTION_STEP_M, height_sample as single_height_sample
from .kettle_return import limited_times
from .taught_replay import hold_for_grip, play_recording, rejoin_section


def height_sample(motion, config, solver, *, settle):
    if not settle or not isinstance(motion, RemoteMotion):
        return single_height_sample(motion, config, solver, settle=settle)
    return recovery.read_again(motion.job, "K02", "湯捨て前の左手先の静止と高さ",
                               lambda cutoff: _height_window(motion, config, solver, cutoff),
                               motion=motion, failures=(recovery.MissingSample,))


def _height_window(motion, config, solver, cutoff):
    settings = config["execution"]
    stable = GraspConvergence(config["grasp_control"], None, settings["command_hz"])
    # Robot I/O samples continuously even when an executor round trip stalls.
    window = round(settings["settle_seconds"] * 1e9)
    start = monotonic_ns()
    deadline = start + window
    # Allow one delayed read to recover while holding position. Never extend
    # the normal settling window for a moving hand or accept expired samples.
    hard_limit = deadline + 3_000_000_000
    retried = False
    stale = round(settings["feedback_stale_seconds"] * 1e9)
    boundary = after = max(motion.last_receipt["sent_ns"], cutoff)
    while monotonic_ns() < deadline:
        motion.check()
        requested = monotonic_ns()
        sample = motion.job.ask("read-joints", history=True)
        motion.check()
        now = monotonic_ns()
        latest = sample["stamp"]
        if now >= deadline:
            if retried or now >= hard_limit or now - requested < stale:
                break
            retried = True
            deadline = min(now + window, hard_limit)
            stable = GraspConvergence(config["grasp_control"], None, settings["command_hz"])
            after = boundary
        if after < latest and 0 <= now - latest <= stale:
            # Check the entire window through the latest sample. An earlier
            # stationary interval must never hide movement at the end.
            for stamp, row in [*sample["history"], (latest, sample["joints"])]:
                if not after < stamp <= latest or now - stamp > stale:
                    continue
                joints = np.asarray(row, dtype=float)
                if joints.shape != (38,) or not np.isfinite(joints).all():
                    raise ObservationUnavailable("左手先の高さ確認に使う関節実測が不正です")
                pose = solver.forward(joints)[1]
                xyz = pose[:3, 3]
                result = stable.update(stamp, xyz, rotation=pose[:3, :3])
                after = stamp
            now = monotonic_ns()
            if after == latest and result["converged"] and now < deadline and now - latest <= stale:
                motion.check()
                return float(xyz[2]), latest
        motion.stop.wait(1 / settings["command_hz"])
    raise recovery.MissingSample(
        f"湯捨て前の左手先の高さ確認が時間切れです（経過 {(monotonic_ns()-start)/1e9:.2f} 秒、"
        f"連続した静止実測 {len(stable.samples)} 点）")


def shifted_left_arm(solver, recording, weight, shift, *, frames=None, start=None, turn=None, position_tolerance_m=None):
    path = recording.copy()
    arm = ARM_INDICES[1]
    if start is not None:
        path[0] = start
    checks = IKFrames(solver)
    for i in np.flatnonzero(weight):
        if i == 0 and start is not None:
            continue
        goal = solver.forward(recording[i])[1]
        goal[:3, 3] += weight[i] * shift
        if turn is not None:
            goal[:3, :3] = Rotation.from_rotvec(weight[i]*turn).as_matrix() @ goal[:3, :3]
        seed = recording[i].copy()
        if i:
            seed[arm] += weight[i] * (path[i-1, arm]-recording[i-1, arm])
        solved = checks.solve(i if frames is None else frames[i], goal, recording[i], seed, 1,
                              position_tolerance_m=position_tolerance_m)
        path[i, arm] = solved[arm]
    checks.finish()
    return path


def scale_forearm_roll(solver, path, clock, scale, frames=None, *, position_tolerance_m=1e-5):
    """Change the tilt of the held bowl in place, about the rim-relative palm path."""
    joint = KAINA_COMMAND_NAMES.index("left_forearm")
    start = path[0, joint]
    excursion = path[:, joint] - start
    peak = int(np.argmax(np.abs(excursion)))
    extra = (scale - 1.) * excursion
    if extra.any():
        if peak == len(path) - 1:
            raise ValueError("建水への湯捨てで左前腕が戻る区間を確認できません")
        # At the peak use the full gain. Rejoin the original upright posture smoothly,
        # even when its forearm angle differs from the angle at the start of the tilt.
        extra[peak:] *= smoothstep((clock[-1] - clock[peak:]) / (clock[-1] - clock[peak]))
        checks = IKFrames(solver)
        for i in np.flatnonzero(extra):
            original = path[i]
            rolled = original.copy()
            rolled[joint] += extra[i]
            goal = solver.forward(rolled)[1]
            goal[:3, 3] = solver.forward(original)[1, :3, 3]
            # Hold the new forearm angle while the other arm joints cancel the palm's lateral drift.
            path[i] = checks.solve(i if frames is None else frames[i], goal, rolled, rolled, 1,
                                   hold_joint=joint, position_tolerance_m=position_tolerance_m)
        checks.finish()
    return dict(scale=scale, start_rad=float(start), original_excursion_rad=float(excursion[peak]),
                commanded_excursion_rad=float(path[peak, joint] - start))


def pickup(job, config, source, commands, times, first, last, start, motion):
    rule = config["kensui_grasp"]
    picking = first == rule["first_frame"]
    if picking:
        observe = rule["observe_frame"]
        play_recording(motion, source, commands, times, first, commands[first:observe+1], start, config["rejoin_frames"])
        shot = taught.observe_tool(job, config, "kensui", motion.last_receipt["sent_ns"])
        start = motion.last_receipt["command"]
        begin = observe
    else:
        shot = job["inputs"]["fixed_kensui"]
        begin = first
    measured = taught.grasp_depth_xyz(config, "kensui", {"side":"left"}, shot, job["run_id"])
    reference = taught.kensui_pour_reference(config, source, pickup=True)
    anchor = taught.motion_anchor_xyz(config, "kensui", measured, reference)
    shift = anchor - reference
    path, clock, knots = taught.recorded_playback(source, commands, begin, last)
    if picking:
        weight = smoothstep(clock / clock[knots[rule["preclosure_frame"]-begin]])
    else:
        placed = clock[knots[source["kensui_pick"]["set_down_frame"]-begin]]
        weight = smoothstep(1. - clock / placed)
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    frames = begin + np.interp(clock, clock[knots], np.arange(len(knots))).round().astype(int)
    rejoin = not picking and shot.get("visual_grip")
    rows = shifted_left_arm(solver, path, weight, shift, frames=frames, start=None if rejoin else start, position_tolerance_m=.0003)
    if picking and job["mode"] == "live" and not getattr(job, "uses_startup_scene", False):
        frame = rule["preclosure_frame"]
        index = frame - begin
        cut = int(knots[index])
        motion.segment("kensui_grasp", rows[:cut+1], clock[:cut+1], first_frame=begin, preview_indices=knots[:index+1])
        check = confirm_recorded_palm(motion, config, solver, 1, solver.forward(rows[cut])[1],
                                      config["grasp_control"]["settled_radius_m"], "kensui_grasp_align",
                                      "建水の把持", max_corrections=0)
        if check.get("warning") or check.get("qwen_approved") or check.get("corrected"):
            hold_for_grip(rows[cut:], np.asarray(motion.last_receipt["command"]), 1, len(rows)-cut-1)
            shot = dict(shot, visual_grip=True)
        motion.segment("kensui_grasp", rows[cut:], clock[cut:]-clock[cut], first_frame=frame,
                       preview_indices=knots[index:]-cut)
    else:
        if rejoin:
            # Blend the accepted arm offset out during the lift, before set-down.
            rows = rejoin_section(rows, np.asarray(start), rule["blend_frames"])
        motion.segment("kensui_grasp" if picking else "kensui_return", rows, clock, first_frame=begin, preview_indices=knots)
    result = boundary_result(job, motion, first, last, "last_motion")
    if picking:
        result["outputs"]["fixed_kensui"] = shot
    result["kensui_pick"] = dict(observed_rim=shot, recorded_rim_xyz_m=reference.tolist(),
                                 used_rim_xyz_m=anchor.tolist(), shift_m=shift.tolist())
    return result


def plan_pour_section(motion, config, solver, precise, clock, plan):
    """Retry only numerical nonconvergence, before submitting this section."""
    try:
        rows, detail = plan(solver, .0003 if precise else None, 1e-5)
        return rows, clock, detail
    except IKPathError as exc:
        if not precise or any(error.tolerances is None or not np.isfinite(
                [error.position_m, error.rotation_rad]).all() for _, error in exc.failures):
            raise
    motion.check()
    settings = config["ik"]
    ordinary = TablePinocchioIK(np.eye(4), dict(settings,
        report_ik_failures=None,
        position_tolerance_m=min(.002, settings.get("position_tolerance_m", .002)),
        rotation_tolerance_rad=min(.035, settings.get("rotation_tolerance_rad", .035))))
    rows, detail = plan(ordinary, None, None)
    speed = config["execution"]["max_speed_rad_s"]
    if speed is None:
        speed = config.get("utensil_feedback", {}).get("joint_speed_rad_s", .45)
    clock = limited_times(rows, clock, speed)
    motion.check()
    recovery.warn(motion, "K04", "湯捨ての精密IKが収束しなかったため、未送信区間を通常のIK許容差で再計算しました。")
    return rows, clock, detail


def pour(job, config, source, commands, times, start, motion):
    rule = source["kensui_pour"]
    first, observe, tilt, upright, last = (rule[k] for k in
        ("first_frame", "observe_frame", "tilt_frame", "upright_frame", "last_frame"))
    if not first < observe < tilt < upright < last:
        raise ValueError("湯捨ての観測・傾け・引き戻し区間が無効です")
    scale = float(rule.get("forearm_rotation_scale", 1.))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("建水への湯捨ての左前腕回転倍率が無効です")
    clearance = rule.get("extra_clearance_m", 0.)
    corrections = rule.get("max_alignment_corrections", 1)
    if not 0 <= clearance <= rule["max_shift_m"] or type(corrections) is not int or not 0 <= corrections <= 3:
        raise ValueError("建水への湯捨ての高さまたは補正回数が無効です")
    recorded_rim = taught.kensui_pour_reference(config, source)
    play_recording(motion, source, commands, times, first, commands[first:observe+1], start, config["rejoin_frames"])
    receipt = motion.last_receipt
    inputs = job["inputs"]
    initial = inputs["initial_tools"].get("kensui") if "initial_tools" in inputs else inputs.get("initial_kensui")
    if job["mode"] == "live":
        after_ns = taught.tool_observation_cutoff(job, receipt["sent_ns"])
        args = dict(after_ns=after_ns, purpose="pour")
        if initial is not None:
            args["initial_kensui"] = initial
        region = inputs.get("initial_tool_regions", {}).get("kensui")
        if region and region.get("run_id") == job["run_id"] and region.get("target") == "kensui":
            args["initial_region"] = region
        def read_rim(cutoff):
            boundary = max(cutoff, after_ns)
            shot = job.ask("observe-grasp-kensui", **dict(args, after_ns=boundary))
            rim = taught.grasp_depth_xyz(config, "kensui", {"side": "left"}, shot, job["run_id"])
            if shot.get("selection") == "initial_fallback":
                taught.confirm_kensui_fallback(config, job["run_id"], initial, args.get("initial_region"), shot, boundary)
            elif shot["monotonic_ns"] <= boundary:
                raise ObservationUnavailable("茶碗を傾ける前の新しい建水の深度がありません")
            return shot, rim

        shot, rim = recovery.read_again(job, "K01", "茶碗を傾ける前の建水の縁", read_rim, motion=motion)
    else:
        rim = recorded_rim
        shot = dict(source="teaching", xyz_m=rim.tolist()) if initial is None else initial
        if initial is not None and (initial.get("source") != "teaching" or initial.get("run_id") != job["run_id"]
                or initial.get("frame") != config["ee_frame"] or not np.array_equal(initial.get("xyz_m"), rim)):
            raise ObservationUnavailable("開始時に読み込んだ建水と湯捨ての録画が一致しません")
    anchor = taught.motion_anchor_xyz(config, "kensui", rim, recorded_rim)
    shift = anchor - recorded_rim
    preview.position_warning(motion, shot, "所作07の建水", shift, rule["max_shift_m"])
    shift[2] += clearance

    # Keep every original 50 Hz joint sample, including the roll into and out of the pour.
    recording, clock, knots = taught.recorded_playback(source, commands, observe, last)
    from .bowl_grip import carry
    carry(motion, recording, observe, knots)
    split, returning = knots[[tilt-observe, upright-observe]]
    settings = config["ik"]
    teaching_height = "kensui" in config.get("recorded_height_targets", ())
    precise_alignment = bool(clearance) or teaching_height
    if precise_alignment:
        # Keep consecutive 50 Hz wrist poses continuous as the rim-relative path changes elbow posture.
        settings = dict(settings, rotation_tolerance_rad=min(settings.get("rotation_tolerance_rad", .035), .001),
                        report_ik_failures=None)
    solver = TablePinocchioIK(np.eye(4), settings)
    entering = smoothstep(clock[:split+1] / clock[split])
    # The cup is already loaded while the arm is stopped for the D435 survey.
    # Estimate vertical tracking error there, then ease one bounded correction into the approach.
    approach_shift = shift.copy()
    height_check = None
    correction_z = 0.
    if teaching_height and job["mode"] == "live":
        commanded_z = solver.forward(np.asarray(receipt["command"]))[1, 2, 3]
        measured_z, stamp = height_sample(motion, config, solver, settle=True)
        error_z = commanded_z - measured_z
        preview.residual_warning(motion, stamp, "湯捨て前の左掌",
                                 ("高さの差", error_z*1000, rule["ee_position_tolerance_m"]*1000, "mm"))
        if rule["ee_position_tolerance_m"] < abs(error_z) <= MAX_PALM_CORRECTION_M:
            correction_z = float(np.clip(error_z, -MAX_HEIGHT_CORRECTION_STEP_M, MAX_HEIGHT_CORRECTION_STEP_M))
            approach_shift[2] += correction_z
        height_check = dict(commanded_z_m=commanded_z, measured_z_m=measured_z, observed_ns=stamp, correction_m=correction_z)
    frames = observe + np.interp(clock, clock[knots], np.arange(len(knots))).round().astype(int)
    def plan_approach(ik, precision, _roll_precision):
        return shifted_left_arm(ik, recording[:split+1], entering, approach_shift, frames=frames[:split+1],
                                position_tolerance_m=precision), None

    approach, approach_clock, _ = plan_pour_section(
        motion, config, solver, precise_alignment, clock[:split+1], plan_approach)
    motion.segment("kensui_pour_approach", approach, approach_clock, first_frame=observe,
                   preview_indices=knots[:tilt-observe+1])
    target = solver.forward(recording[split])[1]
    target[:3, 3] += shift
    def save_alignment(history):
        artifacts.write(artifacts.step_dir(job) / "kensui-alignment.json",
                        dict(observed_rim=shot, used_rim_xyz_m=anchor.tolist(), recorded_rim_xyz_m=recorded_rim.tolist(),
                             approach_height=height_check,
                             extra_clearance_m=clearance, attempts=history))

    check = confirm_recorded_palm(motion, config, solver, 1, target, rule["ee_position_tolerance_m"],
                                  "kensui_pour_align", "建水への湯捨て", angle_tolerance=rule["ee_rotation_tolerance_rad"],
                                  max_corrections=corrections, on_check=save_alignment, prior_translation_m=abs(correction_z))

    # Carry the measured tracking correction through the tilt. Fade it with the rim displacement
    # after the bowl is upright so the next action starts at its exact recorded boundary.
    turn = None
    if check["corrected"] or correction_z:
        sent = solver.forward(np.asarray(motion.last_receipt["command"]))[1]
        shift = shift + sent[:3, 3] - target[:3, 3]
        turn = Rotation.from_matrix(sent[:3, :3] @ target[:3, :3].T).as_rotvec()
    leaving = smoothstep(np.clip((clock[-1]-clock[split:])/(clock[-1]-clock[returning]), 0., 1.))
    def plan_tilt(ik, precision, roll_precision):
        rows = shifted_left_arm(ik, recording[split:], leaving, shift, frames=frames[split:],
                                start=motion.last_receipt["command"], turn=turn, position_tolerance_m=precision)
        detail = scale_forearm_roll(ik, rows[:returning-split+1], clock[split:returning+1], scale,
                                    frames[split:returning+1], position_tolerance_m=roll_precision)
        return rows, detail

    tilted, tilt_clock, forearm = plan_pour_section(
        motion, config, solver, precise_alignment, clock[split:], plan_tilt)
    motion.segment("kensui_pour", tilted, tilt_clock, first_frame=tilt, preview_indices=knots[tilt-observe:]-split)
    result = boundary_result(job, motion, first, last, "last_motion")
    result["kensui_pour"] = dict(recording=source["session"], episode=source["episode"], observed_rim=shot,
                                 recorded_rim_xyz_m=recorded_rim.tolist(), used_rim_xyz_m=anchor.tolist(),
                                 shift_m=(anchor-recorded_rim).tolist(),
                                 approach_height=height_check, before_tilt=check, extra_clearance_m=clearance, left_forearm=forearm)
    return result
