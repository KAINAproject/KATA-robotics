"""Play a complete teaching episode with frame-indexed handoffs to grasp policies."""
from functools import partial
import logging
import time

import numpy as np
from scipy.spatial.transform import Rotation
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.reference_replay.pinocchio_ik import ARM_INDICES, IKError, IKFrames, TablePinocchioIK
from policies.reference_replay.segments import smoothstep
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF

from kata import taught
from kata.detection import GraspNotConverged, ObservationUnavailable, TargetNotDetected
from kata.grasp_geometry import (FIXED_BOWL_SOURCES, GRASP_NAMES, GraspConvergence, first_entry, grasp_window,
                                 grasp_windows, recorded_section)
from kata.modules import read, step_dir, write
from kata.motion_client import RemoteMotion
from . import catchreal_fingers, cup_wrist, preview
from . import bowl_grip, recovery
from .cup_wrist import RIGHT_FINGERS
from .artifacts import boundary_result, digest, read_arrays, save_arrays


LEFT_THUMB = [i for i, name in enumerate(KAINA_COMMAND_NAMES) if name.startswith("left_thumb_")]
LEFT_THUMB_MPA = LEFT_THUMB.index(KAINA_COMMAND_NAMES.index("left_thumb_mpa"))


def ik_for_phase(config, *, preflight):
    """Keep solving to the nominal precision, but bound the final residual by phase."""
    ik = config["ik"]
    key = "preflight_position_limit_m" if preflight else "live_position_limit_m"
    if key not in ik:
        return config
    limit = float(ik[key])
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid IK position limit")
    return dict(config, ik=dict(ik, position_limit_m=limit))


def _hold_joint_angle(values, angle, first, last, transition):
    """Hold a joint angle over the inclusive interval and blend with the surrounding commands."""
    if not np.isfinite(angle) or abs(angle) > 3.14:
        raise ValueError("Invalid joint hold angle")
    begin = max(0, first - transition)
    end = min(len(values) - 1, last + transition)
    frames = np.arange(begin, end + 1)
    weight = np.clip(1 - np.maximum(first - frames, frames - last) / max(1, transition), 0, 1)
    weight = weight**2 * (3 - 2 * weight)
    section = values[begin:end+1]
    section[:] = section + weight * (angle - section)
    values[first:last+1] = angle


def caddy_thumb_mpf(commands, config):
    rule = config.get("caddy_grasp")
    if rule is None:
        return commands
    first, released, last = (rule[key] for key in ("first_frame", "released_frame", "last_frame"))
    if not 0 <= first < released < last < len(commands):
        raise ValueError("Invalid caddy thumb MPF hold interval")
    result = commands.copy()
    joint = KAINA_COMMAND_NAMES.index("right_thumb_mpf")
    _hold_joint_angle(result[first:last+1, joint], rule["thumb_mpf_rad"], 0, released-first, last-released)
    return result


def cup_thumb_mpa(commands, config, windows):
    settings = config.get("cup_pick", {}).get("live_thumb_mpa", {})
    if not settings:
        return commands
    result = commands.copy()
    transition = config["rejoin_frames"]
    for side, rule in settings.items():
        grasp = windows[side + "-cup"]
        release = rule["release_frame"]
        if not grasp["end_frame"] <= release < len(commands):
            raise ValueError("Invalid live cup thumb MPA release frame")
        thumb = result[:, KAINA_COMMAND_NAMES.index(side + "_thumb_mpa")]
        _hold_joint_angle(thumb, rule["angle_rad"], grasp["start_frame"], release, transition)
        if "approach_angle_rad" in rule:
            # Open after the preceding task, then blend back into the hold as the fingers close.
            approach = grasp["approach_frame"]
            ramp = min(transition, grasp["start_frame"] - approach)
            _hold_joint_angle(thumb, rule["approach_angle_rad"], approach + ramp, grasp["end_frame"], ramp)
    return result


def live_thumb_commands(commands, config, windows):
    result = cup_thumb_mpa(commands, config, windows)
    kettle = windows.get("kettle", {})
    if not kettle.get("hold_thumb_open"):
        return result

    first = kettle["preclosure_frame"]
    released = config["kettle_return"]["last_frame"]
    if not 0 <= first <= kettle["end_frame"] <= released < len(result):
        raise ValueError("Invalid kettle thumb hold interval")
    if result is commands:
        result = result.copy()
    opened = result[first, LEFT_THUMB]
    result[first:released+1, LEFT_THUMB] = opened

    # Meet the next approach's thumb command without revisiting the kettle's grip.
    end = min(released + config["rejoin_frames"], len(result)-1)
    phase = np.linspace(0., 1., end-released+1)
    weight = (phase**2 * (3 - 2*phase))[:, None]
    result[released+1:end, LEFT_THUMB] = ((1-weight)*opened + weight*result[end, LEFT_THUMB])[1:-1]
    return result


def whisk_pickup_roll(commands, solver, source, spec):
    """Roll before the DP handoff, hold through closure, then blend back into lift."""
    from .bowl_placement import _whisk_roll_path

    begin = spec["approach_frame"] + source["blend_in_frames"]
    ready = spec["start_frame"]
    release = source["post_grip_resume_frame"]
    finish = source.get("pickup_forearm_return_frame", source["frame_pairs"][-2][0])
    if not begin < ready < spec["grasp_frame"] <= release < finish <= source["frame_pairs"][-1][0] < len(commands):
        raise ValueError("茶筅の前腕補正区間が把持教示と一致しません")
    frames = np.arange(begin + 1, finish)
    phase = np.minimum((frames - begin) / (ready - begin), (finish - frames) / (finish - release))
    phase = np.clip(phase, 0., 1.)
    weight = phase**2 * (3 - 2*phase)
    joint = KAINA_COMMAND_NAMES.index("right_forearm")
    angles = commands[frames, joint] + np.deg2rad(source["pickup_forearm_offset_deg"]) * weight
    result = commands.copy()
    result[frames] = _whisk_roll_path(commands[frames], solver, angles, np.zeros((len(frames), 3)))
    return result


def prepare(job, config):
    info = taught.bundle(config)
    recording = taught.base_trajectory(config)
    commands, times = recording["commands"], recording["time_s"]
    if (recording["names"].tolist() != list(KAINA_COMMAND_NAMES) or commands.shape != (len(times), 38)
            or len(times) != info["frames"] or not np.array_equal(times, np.arange(len(times))/info["fps"])):
        raise ValueError("Unexpected teaching joint order, shape or clock")
    commands = caddy_thumb_mpf(commands, config)
    windows = grasp_windows(config, taught.ROOT)
    finger_arrays = {}
    finger_report = {}
    if job["mode"] == "live":
        catchreal_fingers.validate(config)
        commands = live_thumb_commands(commands, config, windows)
        source = config.get("cup_pick", {}).get("right_grasp_reference")
        if source and not recorded_section(config, windows["right-cup"]["start_frame"], windows["right-cup"]["end_frame"]):
            from .cup_fingers import RIGHT_FINGERS, right_grasp_reference
            fingers, source_frames = right_grasp_reference(source)
            grasp = windows["right-cup"]
            frame = grasp["end_frame"]
            # A section with no DP also arrives with the pre-closure fingers.
            preclose = grasp["preclosure_frame"]
            commands[preclose:frame+1, RIGHT_FINGERS] = commands[preclose, RIGHT_FINGERS]
            end = min(frame + config["rejoin_frames"] + 1, len(commands))
            blend = smoothstep(np.linspace(0., 1., end-frame))[1:, None]
            native = recording["commands"][frame+1:end, RIGHT_FINGERS]
            commands[frame+1:end, RIGHT_FINGERS] = (1 - blend) * fingers[-1] + blend * native
            finger_arrays["right_grasp_fingers"] = fingers
            finger_report["right_cup_grasp"] = dict(frame=frame, source_frames=source_frames, **source)
    recording = taught.with_recorded_sections(config, dict(recording, commands=commands))
    commands, times = recording["commands"], recording["time_s"]
    cloth = config.get("chakin_placement", {})
    if "preshape_hold_frame" in cloth:
        frame = cloth["preshape_hold_frame"]
        commands = commands.copy()
        # Keep the three fingers curled after the first taught closure (R3).
        for column, joint in enumerate(KAINA_COMMAND_NAMES):
            if joint.startswith(("right_middle_", "right_ring_", "right_pinky_")):
                angle = commands[frame, column]
                _hold_joint_angle(commands[:, column], angle, frame, cloth["release_frame"], config["rejoin_frames"])
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    whisk = config.get("recorded_grasp", {})
    if job["mode"] == "live" and whisk.get("target") == "chasen" and whisk.get("pickup_forearm_offset_deg"):
        rolled = whisk_pickup_roll(commands, solver, whisk, windows["chasen"])
        if lift := taught.whisk_lift_reference(config):
            first = lift["frame_pairs"][0][0]
            rolled[first+1:] = commands[first+1:]
        commands = rolled
    palms = np.stack([solver.forward(q) for q in commands])
    previous = -1
    for name, spec in sorted(windows.items(), key=lambda item: item[1]["start_frame"]):
        if not previous < spec["start_frame"] < spec["end_frame"] < len(times)-1:
            raise ValueError("Grasp windows overlap or exceed the recording")
        previous = spec["end_frame"]
        if "grasp_control" in config and ("measured_reference" in spec or not recorded_section(config, spec["start_frame"], spec["end_frame"])):
            hand = ("right", "left").index(spec["side"])
            start = spec["approach_frame"]
            path = palms[start:spec["end_frame"]+1, hand, :3, 3]
            target = spec["grasp_xyz_m"]
            if name == "kettle" and "measured_reference" not in spec:
                target = np.asarray(target) + taught.nominal_kettle_offset(config)
            entry = start + first_entry(path, target, spec["entry_radius_m"])
            if entry != spec["start_frame"]:
                raise ValueError("Planned replay and imported grasp approach disagree")
    directory = step_dir(job) / "plan"
    directory.mkdir()
    checksum = save_arrays(directory / "trajectory.npz", commands=commands, time_s=times, ee_root_poses=palms,
                           **finger_arrays)
    report = dict(reference_sha256=config["reference"]["bundle_sha256"], trajectory_sha256=checksum,
                  urdf_sha256=digest(V4_URDF), joint_contract_sha256=digest(MODEL_SOURCE),
                  mode=job["mode"], ee_frame=config["ee_frame"], planned_at_ns=time.time_ns(), **finger_report)
    if arm_reference := config["grasps"].get("kettle", {}).get("arm_reference"):
        report["kettle_arm_reference"] = arm_reference
    if prefix := config.get("trajectory_prefix"):
        report["trajectory_prefix"] = prefix
    if source := config.get("recorded_grasp"):
        report["recorded_grasp"] = source
    if config.get("idle_fingers"):
        report["idle_fingers"] = config["idle_fingers"]
    if sections := config.get("recorded_sections"):
        report["recorded_sections"] = sections
    if config.get("chasen_placement", {}).get("reference"):
        report["chasen_placement"] = config["chasen_placement"]
    if pin := config.get("measured_grasps_sha256"):
        report["measured_grasps_sha256"] = pin
    if pin := config.get("caddy_reference_sha256"):
        taught.caddy_reference(config)
        report["caddy_reference_sha256"] = pin
    if source := config.get("caddy_arm_reference"):
        report["caddy_arm_reference"] = source
    if pin := config.get("grasp_predictions_sha256"):
        report["grasp_predictions_sha256"] = pin
    write(directory / "plan.json", report)
    return dict(session=info["session"], episode=info["episode"], frames=len(times),
                duration_s=float(times[-1]), outputs={"plan":job["step"]})


def load(job, config):
    directory = step_dir(job, "plan") / "plan"
    report = read(directory / "plan.json")
    whisk = config.get("chasen_placement", {})
    if (report["reference_sha256"] != config["reference"]["bundle_sha256"] or report["mode"] != job["mode"]
            or report.get("trajectory_prefix") != config.get("trajectory_prefix")
            or report.get("recorded_grasp") != config.get("recorded_grasp")
            or report.get("idle_fingers") != config.get("idle_fingers")
            or report.get("recorded_sections") != config.get("recorded_sections")
            or report.get("chasen_placement") != (whisk if whisk.get("reference") else None)
            or report.get("measured_grasps_sha256") != config.get("measured_grasps_sha256")
            or report.get("caddy_reference_sha256") != config.get("caddy_reference_sha256")
            or report.get("caddy_arm_reference") != config.get("caddy_arm_reference")
            or report.get("grasp_predictions_sha256") != config.get("grasp_predictions_sha256")
            or report.get("kettle_arm_reference") != config["grasps"].get("kettle", {}).get("arm_reference")
            or report["ee_frame"] != config["ee_frame"] or report["urdf_sha256"] != digest(V4_URDF)
            or report["joint_contract_sha256"] != digest(MODEL_SOURCE)):
        raise ValueError("Teaching plan belongs to another recording, mode or robot model")
    data = read_arrays(directory / "trajectory.npz", report["trajectory_sha256"])
    if "right_cup_grasp" in report:
        report["right_cup_grasp"]["fingers"] = data["right_grasp_fingers"]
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


def advance_cup_descent(section, commands, spec, offset, rule, solver):
    """Move the landing toward the bowl and take that travel out of the low approach."""
    entry, landing = spec["approach_frame"], rule["landing_frame"]
    advance = rule["advance_m"]
    if not entry < landing <= spec["start_frame"] < spec["grasp_frame"] or not np.isfinite(advance) or advance < 0:
        raise ValueError("茶碗へ手を下ろす位置の設定が無効です")
    poses = np.stack([solver.forward(row)[0] for row in section[:spec["grasp_frame"]-entry]])
    center = (np.asarray(spec["reference_bowl_xyz_m"]) + offset)[:2]
    grip = (np.asarray(spec["grasp_xyz_m"]) + offset)[:2]
    grip_radius = np.linalg.norm(grip-center)
    away = poses[:, :2, 3] - center
    radius = np.linalg.norm(away, axis=1)
    landing_travel = radius[landing-entry] - grip_radius
    if landing_travel <= 0:
        return
    fraction = min(1., advance / landing_travel)
    distance = np.minimum(advance, fraction * np.maximum(radius-grip_radius, 0.))
    t = np.minimum(np.arange(len(poses)) / (landing-entry), 1.)
    distance *= t*t*(3-2*t)
    path = IKFrames(solver)
    for i in np.flatnonzero(distance > 0):
        goal = poses[i].copy()
        goal[:2, 3] -= away[i] * (distance[i] / radius[i])
        solved = path.solve(entry+i, goal, commands[i], section[i], 0, position_tolerance_m=.0003)
        section[i, ARM_INDICES[0]] = solved[ARM_INDICES[0]]
    path.finish()


def retarget_grasp_section(commands, palms, first, start, spec, offset, blend_frames, solver, rotation=None,
                           *, approach_lead_m=0., require_solution=False, hold_until_frame=None, entry_lift_m=0., approach_solver=None):
    """Translate the grasping palm and retain the taught orientation and finger commands."""
    hand = ("right", "left").index(spec["side"])
    arm = ARM_INDICES[hand]
    frames = first + np.arange(len(commands))
    # Introduce the measured shift at approach entry. Keep it through closure and
    # merge back into the taught carry once the object is in the hand.
    pickup_end = spec["recorded_until_frame"] + 1
    if hold_until_frame is not None:
        pickup_end = max(pickup_end, hold_until_frame)
    weight = np.clip(np.minimum(frames-spec["approach_frame"], pickup_end+blend_frames-frames) / blend_frames, 0, 1)
    weight = weight**2 * (3-2*weight)
    if rotation is not None:
        # Ease into the demonstrated orientation over the entire approach, and carry
        # the sent orientation through closure before blending back into the teaching.
        turn = np.clip((frames-spec["approach_frame"])/(spec["start_frame"]-spec["approach_frame"]),0,1)
        turn = turn**2 * (3-2*turn) * weight
        rotations = Rotation.from_rotvec(turn[:,None]*rotation.as_rotvec()).as_matrix()
    section = commands.copy()
    active = weight > 0.
    if approach_lead_m and rotation is None and not np.any(offset):
        active &= frames < spec["grasp_frame"]
    path = IKFrames(approach_solver if approach_solver is not None else solver)
    for i in np.flatnonzero(active):
        goal = palms[i, hand].copy()
        goal[:3, 3] += weight[i] * offset
        if entry_lift_m and first == spec["approach_frame"] and frames[i] <= spec["grasp_frame"]:
            # Hand entry cuts this segment asynchronously. Keep even the final knot raised.
            goal[2, 3] += weight[i] * entry_lift_m
        if approach_lead_m and frames[i] < spec["grasp_frame"]:
            toward = np.asarray(spec["grasp_xyz_m"]) + offset - goal[:3, 3]
            distance = np.linalg.norm(toward)
            # Approach the grip on the near wall, easing the lead out as the fingers reach it.
            goal[:3, 3] += weight[i] * min(.5, approach_lead_m / max(distance, 1e-9)) * toward
        if rotation is not None:
            goal[:3, :3] = rotations[i] @ goal[:3, :3]
        seed = commands[i].copy()
        if i:
            seed[arm] += section[i-1, arm] - commands[i-1, arm]
        else:
            seed[arm] = start[arm]
        # Prefer the standard solution. Retry only failed approach knots with the entry limits.
        if approach_solver is not None:
            try:
                solved = solver.solve(goal, commands[i], seed, hand)[0]
            except IKError:
                solved = path.solve(frames[i], goal, commands[i], seed, hand, rotation_weight=.05)
        else:
            solved = path.solve(frames[i], goal, commands[i], seed, hand)
        section[i, arm] = solved[arm]
    path.finish(require_solution=require_solution)
    return section


def chasen_approach_candidates(entry_to_grasp, radius, tolerance):
    """Raise and retract the pre-grasp while retaining the taught approach side and DP range."""
    direction = np.r_[entry_to_grasp[:2], 0.]
    length = np.linalg.norm(direction)
    if length <= 0.:
        return []
    direction /= length
    # Leave room for the IK solve error at the edge of the DP entry region.
    usable_radius = radius - tolerance
    candidates = []
    for rise in radius * np.arange(.15, .66, .10):
        for retract in radius * np.arange(0., .51, .10):
            correction = np.array([-retract, 0., rise])
            remaining = entry_to_grasp - correction
            along = remaining @ direction
            across = np.linalg.norm(remaining - along * direction)
            if across >= usable_radius:
                continue
            advance = max(0., along - np.sqrt(usable_radius**2 - across**2))
            if along - advance < length / 2:
                continue
            candidates.append(correction + advance * direction)
    return sorted(candidates, key=np.linalg.norm)


def replan_chasen_approach(solve_section, commands, palms, spec, solver, offset, rotation, tolerance):
    endpoint = palms[-1, 0]
    relative_grasp = np.asarray(spec["grasp_xyz_m"]) - endpoint[:3, 3]
    for correction in chasen_approach_candidates(relative_grasp, spec["entry_radius_m"], tolerance):
        # Check the handoff first, then solve the complete path with the same eased correction.
        goal = endpoint.copy()
        goal[:3, 3] += offset + correction
        if rotation is not None:
            goal[:3, :3] = rotation.as_matrix() @ goal[:3, :3]
        try:
            solver.solve(goal, commands[-1], commands[-1], 0)
            section = solve_section(offset + correction, blend_frames=len(commands) - 1)
        except IKError:
            continue
        logging.info("茶筅の接近経路を再計算しました（追加補正 XYZ %.1f, %.1f, %.1f mm）",
                     *(1000 * correction))
        return section
    raise GraspNotConverged("茶筅を手首DPの接近範囲に捉えられる右腕の軌道が見つかりませんでした")


def observe_bowl(job, config, spec, name, *, after_ns=None, allow_contents=False):
    args = {"allow_contents": True} if allow_contents else {}
    if after_ns is None:
        after_ns = job["inputs"]["last_motion_receipt"]["sent_ns"]
    shot = taught.observe_tool(job, config, name, after_ns, **args)
    if (shot.get("source") != spec.get("bowl_position_source") or shot.get("run_id") != job["run_id"]
            or shot.get("side") != spec["side"] or shot.get("frame") != config["ee_frame"]):
        raise ObservationUnavailable("今回の所作に対応する茶碗の新しいD435深度を取得できませんでした")
    return shot


def observe_grasp_bowl(job, config, spec, name, motion):
    rule = config.get(name.replace("-", "_") + "_dp3", {})
    if (job["mode"] != "live" or getattr(job, "uses_startup_scene", False)
            or rule.get("mode") != "live" or rule.get("table_xy") != "cup_pose"):
        return observe_bowl(job, config, spec, name)

    # Reacquire the whole anchor before retargeting either arm. Replacing just
    # the finger recording after approach would mix two different bowl poses.
    def read(cutoff):
        shot = observe_bowl(job, config, spec, name, after_ns=cutoff or None)
        bowl_grip.recording(rule, shot, name)
        return shot

    return recovery.read_again(job, "B02", "茶碗の高さと中心位置", read, motion=motion,
                               failures=(bowl_grip.BowlHeightOutOfRange,))


def object_section(job, config, commands, palms, first, last, start, *, initial_shot=None):
    if job.get("mode") != "live":
        return commands, {}
    live = taught.grasp_profile(config, "live")
    blend = config["rejoin_frames"]
    ik_target = job.get("args", {}).get("ik_grasp")
    if ik_target is not None:
        name = ik_target
        spec = grasp_window(live, name, taught.ROOT)
        if not first == spec["approach_frame"] < spec["preclosure_frame"] <= spec["grasp_frame"] < last:
            raise ValueError("IK把持の区間に教示の接近と指閉じが必要です")
        if name in {"right-cup", "left-cup"}:
            if spec.get("bowl_position_source") not in FIXED_BOWL_SOURCES:
                raise ValueError("IKでの茶碗の把持にはD435の位置推定が必要です")
            shot = observe_bowl(job, config, spec, name)
            measured = np.asarray(shot.get("xyz_m"), dtype=float)
            reference = np.asarray(spec["reference_bowl_xyz_m"], dtype=float)
            if (shot.get("target") != "bowl" or shot.get("landmark") != "bowl_center" or shot.get("camera") != "d435"
                    or measured.shape != (3,) or reference.shape != (3,) or not np.isfinite([measured, reference]).all()):
                raise ObservationUnavailable("茶碗のD435深度座標が不正です")
            solver = TablePinocchioIK(np.eye(4), config["ik"])
            section = retarget_grasp_section(commands, palms, first, start, spec, measured-reference, blend, solver)
            return section, {"fixed_bowl": shot}
    else:
        for name, settings in live.get("grasps", {}).items():
            if not settings.get("retarget_approach"):
                continue
            spec = grasp_window(live, name, taught.ROOT)
            if last > spec["approach_frame"] and first < spec["recorded_until_frame"]+1+blend:
                break
        else:
            return commands, {}
    begin = spec["approach_frame"]
    end = spec["recorded_until_frame"] + 1
    hand = ("right", "left").index(spec["side"])
    anchor_key = "fixed_" + name
    lift_key = name + "_lift_offset_m"
    inputs = job["inputs"]
    shot = inputs.get(anchor_key)
    outputs = {}
    boundary_ns = inputs["last_motion_receipt"]["sent_ns"]
    if first == begin:
        from .utensil_feedback import anchor_for_approach
        shot = initial_shot or anchor_for_approach(job, config, name, spec, boundary_ns)
        outputs[anchor_key] = shot
    elif first >= end and shot is None:
        return commands, {}  # Only the next checkbox (pouring) was selected.
    elif not shot or not 0 < shot.get("monotonic_ns", 0) <= boundary_ns:
        raise ObservationUnavailable(f"教示接近に使う{GRASP_NAMES[name]}の深度がありません")
    delta = taught.object_offset(config, name, spec, shot, job["run_id"])
    if name == "kettle":
        delta -= taught.nominal_kettle_offset(config)
    alternate = taught.alternate_grasp(spec, shot["xyz_m"])
    rotation = Rotation.from_quat(alternate["rotation_from_reference_xyzw"]) if alternate else None
    if ik_target == "chakin" and "measured_grasp_orientation_xyzw" in spec:
        # This recording replays commanded joints. Align its closure to the
        # measured palm from the same demonstration before applying the live offset.
        nominal = palms[spec["grasp_frame"] - first, hand]
        delta += np.asarray(spec["grasp_xyz_m"]) - nominal[:3, 3]
        taught_rotation = Rotation.from_quat(spec["measured_grasp_orientation_xyzw"])
        if rotation is not None:
            taught_rotation = rotation * taught_rotation
        rotation = taught_rotation * Rotation.from_matrix(nominal[:3, :3]).inv()
    if first == begin and name == "kettle":
        preview.kettle_grasp(job, shot)
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    if first == spec["end_frame"]:
        # Preserve the DP's actual sent endpoint while playing the taught finger closure.
        sent = solver.forward(start)[hand]
        delta = sent[:3, 3] - palms[0, hand, :3, 3]
        outputs[lift_key] = delta.tolist()
        if rotation is not None:
            rotation = Rotation.from_matrix(sent[:3, :3] @ palms[0, hand, :3, :3].T)
            outputs[name+"_lift_rotation_xyzw"] = rotation.as_quat().tolist()
    elif first > spec["end_frame"] and lift_key in inputs:
        delta = np.asarray(inputs[lift_key])
        if rotation is not None:
            rotation = Rotation.from_quat(inputs[name+"_lift_rotation_xyzw"])
    retryable = name == "chasen" and ik_target is None and (first, last) == (begin, spec["start_frame"])
    # The cloth carry starts after the taught lift. Preserve its grasp offset up to that handoff.
    placement = config.get("chakin_placement", {}) if name == "chakin" else {}
    hold_until = placement.get("first_frame") if "carry_rejoin_frames" in placement else None
    solve_section = partial(retarget_grasp_section, commands, palms, first, start, spec,
                            blend_frames=blend, solver=solver, rotation=rotation, require_solution=retryable,
                            hold_until_frame=hold_until)
    try:
        section = solve_section(delta)
    except IKError:
        if not retryable:
            raise
        section = replan_chasen_approach(solve_section, commands, palms, spec, solver, delta, rotation,
                                         config["ik"]["position_tolerance_m"])
    return section, outputs


def play_left_cup_fingers(motion, config, section, times, first, begin, end, *, closing):
    from .cup_fingers import move_thumb, wait_for_thumb

    split = begin - first
    if not 0 <= split < end - first < len(section):
        raise ValueError("Left cup finger motion is outside the taught section")
    if split:
        motion.segment("taught_reference", section[:split+1], times[first:begin+1], first_frame=first)
        start = np.asarray(motion.last_receipt["command"])
    else:
        start = section[0]
    target = section[end-first, LEFT_THUMB].copy()
    if not closing:
        target[LEFT_THUMB_MPA] = config["cup_pick"]["live_thumb_mpa"]["left"]["approach_angle_rad"]
    action = "close" if closing else "open"
    move_thumb(motion, config, "left_cup_thumb_" + action, start, LEFT_THUMB, target, config["rejoin_frames"])
    receipt = motion.last_receipt
    settings = config["execution"]
    tolerance = np.full(len(LEFT_THUMB), np.deg2rad(5))
    tolerance[LEFT_THUMB_MPA] = settings["home_tolerance_rad"]
    state = "握る" if closing else "開く"
    wait_for_thumb(motion, settings, LEFT_THUMB, target, tolerance,
                   f"左手の親指を{state}動作", after_ns=receipt["sent_ns"])
    remaining = section[split:].copy()
    count = end - begin + 1 if closing else len(remaining)
    remaining[:count, LEFT_THUMB] = target
    remaining = rejoin_section(remaining, np.asarray(receipt["command"]), config["rejoin_frames"])
    motion.segment("taught_reference", remaining, times[begin:first+len(section)], first_frame=begin)


def play_kensui_section(job, config, motion, commands, times, palms, first, last, start):
    from .cup_fingers import wait_for_thumb

    rule = config["kensui_grasp"]
    observe, preclosure, carry, released = (
        rule[key] for key in ("observe_frame", "preclosure_frame", "carry_frame", "last_frame"))
    transition = config["rejoin_frames"]
    blend = rule["blend_frames"]
    if not (0 <= rule["first_frame"] < observe < preclosure < carry < released < len(times)
            and 0 < blend <= preclosure-observe and 0 < transition <= preclosure-observe):
        raise ValueError("Invalid Kensui approach and release frames")

    picking = first == rule["first_frame"]
    begin = first
    if picking:
        # The hand moves out of the D435 view of the bowl before we measure it.
        retreat = rejoin_section(commands[first:observe+1], start, transition)
        motion.segment("taught_reference", retreat, times[first:observe+1], first_frame=first)
        receipt = motion.last_receipt
        shot = taught.observe_tool(job, config, "kensui", receipt["sent_ns"])
        begin, start = observe, np.asarray(receipt["command"])
    else:
        shot = job["inputs"]["fixed_kensui"]
        if not 0 < shot.get("monotonic_ns", 0) <= job["inputs"]["last_motion_receipt"]["sent_ns"]:
            raise ObservationUnavailable("建水を掴んだときの観測時刻が一致しません")

    spec = dict(side="left", approach_frame=observe, recorded_until_frame=released-1,
                reference_object_xyz_m=rule["taught_rim_xyz_m"])
    shift = taught.object_offset(config, "kensui", spec, shot, job["run_id"])
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    section = retarget_grasp_section(commands[begin:last+1], palms[begin:last+1], begin, start,
                                     spec, shift, blend, solver)
    mpa = LEFT_THUMB[LEFT_THUMB_MPA]
    opened = rule["thumb_mpa_rad"]
    _hold_joint_angle(section[:, mpa], opened, transition if picking else 0, len(section)-1, transition)
    section = rejoin_section(section, start, transition)
    if picking:
        split = preclosure - begin
        motion.segment("taught_reference", section[:split+1], times[begin:preclosure+1], first_frame=begin)
        receipt = motion.last_receipt
        settings = config["execution"]
        wait_for_thumb(motion, settings, [mpa], np.array([opened]), settings["home_tolerance_rad"],
                       "建水を掴む前の左親指のMPA", after_ns=receipt["sent_ns"])
        section = rejoin_section(section[split:], np.asarray(receipt["command"]), transition)
        begin = preclosure

    motion.segment("taught_reference", section, times[begin:last+1], first_frame=begin)
    result = boundary_result(job, motion, first, last, "last_motion")
    if picking:
        result["outputs"]["fixed_kensui"] = shot
    return result


def depth_grasp_target(job, config, name, spec, after):
    cup = name in {"left-cup", "right-cup"}
    shot = (observe_bowl(job, config, spec, name, after_ns=after) if cup else
            taught.observe_tool(job, config, name, after))
    if shot.get("monotonic_ns", 0) <= after or shot.get("source") not in FIXED_BOWL_SOURCES:
        raise ObservationUnavailable("把持補正用の新しいD435深度がありません")
    if cup:
        if shot.get("target") != "bowl" or shot.get("camera") != "d435" or shot.get("landmark") != "bowl_center":
            raise ObservationUnavailable("補正用の茶碗中心を取得できません")
        reference = spec["reference_bowl_xyz_m"]
    else:
        taught.grasp_depth_xyz(config, name, spec, shot, job["run_id"])
        reference = spec["reference_object_xyz_m"]
    xyz = np.asarray(shot.get("measured_xyz_m", shot["xyz_m"]), dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ObservationUnavailable("D435深度の把持基準点が無効です")
    return np.asarray(spec["grasp_xyz_m"]) + xyz - reference, shot


def recovery_notice(job, message):
    path = step_dir(job).parent / "recovery-notices.json"
    notices = read(path) if path.exists() else []
    notices.append(dict(id=str(time.monotonic_ns()), message=message, time_ms=time.time_ns() // 1_000_000))
    write(path, notices[-16:])


def warn_grip_height(job, name, height, minimum, stamp):
    """Report measured clearance only after the grasp pose has settled."""
    if not np.isfinite(height):
        raise ObservationUnavailable("把持直前のEE高さが不正です")
    if minimum is None or height >= minimum:
        return
    label = {"chasen": "茶筅", "chakin": "茶巾", "kettle": "やかん", "caddy": "棗"}.get(name, name)
    message = (f"警告：{label}把持直前のEE高さは{height*1000:.1f} mmです。"
               f"目安の{minimum*1000:.1f} mmを下回りましたが、静止を確認したため握ります。")
    logging.warning("%s", message)
    recovery_notice(job, message)
    write(step_dir(job) / f"{name}-height-warning.json", dict(
        level="warning", message=message, height_m=height, minimum_m=minimum, measured_ns=stamp))


def grasp_review_enabled(job):
    if not job or job.get("mode") != "live":
        return False
    switch = step_dir(job).parent / "auto-recovery.json"
    return switch.is_file() and read(switch) is True


def visual_decision(job, motion, side, target, action, stamp, *, previous_ns=None):
    """Authorize only this action at this stationary observation."""
    if job.get("mode") != "live":
        return "human_check"
    motion.check()
    review = dict(side=side, target=target, next_action=action, observed_ns=stamp)
    if previous_ns is not None:
        review["previous_ns"] = previous_ns
    answer = job.ask("assess-task-readiness", failure="教示位置とのずれ。実測は静止",
                     grasp_review=review, checkpoint=f"{target}：{action}")
    motion.check()
    if (answer.get("grasp_review") != review
            or min(answer.get("wrist_ns", 0), answer.get("camera_stamp_ns", 0)) <= stamp):
        return "human_check"
    return answer.get("decision", "human_check")


def visual_permission(job, motion, side, target, action, stamp):
    return visual_decision(job, motion, side, target, action, stamp) == "can_continue"


class ReviewPoseChanged(GraspNotConverged):
    def __init__(self, q, stamp):
        super().__init__("続行判定前と異なる姿勢で静止しました")
        self.sample = q, stamp


def held_after_review(motion, config, solver, hand, pose):
    """Reject motion during inference, independently of distance to the teaching."""
    from .kettle_return import fresh_feedback, settle_settings
    control = config["grasp_control"]
    stable = GraspConvergence(control, None, config["execution"]["command_hz"])
    shifted = GraspConvergence(control, None, config["execution"]["command_hz"])
    anchor = None
    for q, stamp in fresh_feedback(motion, settle_settings(motion, config["execution"]), after=time.monotonic_ns()):
        actual = solver.forward(q)[hand]
        rotation = actual[:3, :3]
        if not np.isfinite(actual).all():
            raise ObservationUnavailable("続行判定後の手先実測が不正です")
        same = (np.linalg.norm(actual[:3, 3] - pose[:3, 3]) <= control["settled_spread_m"]
                and Rotation.from_matrix(rotation @ pose[:3, :3].T).magnitude() <= np.radians(.25))
        if not same:
            stable.samples.clear()
            if anchor is None or Rotation.from_matrix(rotation @ anchor.T).magnitude() > np.radians(.25):
                anchor = rotation.copy()
                shifted.samples.clear()
            if shifted.update(stamp, actual[:3, 3], rotation=actual[:3, :3])["converged"]:
                motion.check()
                raise ReviewPoseChanged(q, stamp)
            continue
        shifted.samples.clear()
        anchor = None
        if stable.update(stamp, actual[:3, 3], rotation=actual[:3, :3])["converged"]:
            motion.check()
            return q, stamp
    raise ObservationUnavailable("続行判定後の静止を確認できません")


def confirm_visual_approval(job, motion, config, solver, hand, pose, target, action, stamp, *, outside=None):
    """Recheck a changed stationary pose once, before consuming visual approval."""
    try:
        return held_after_review(motion, config, solver, hand, pose)
    except ReviewPoseChanged as changed:
        q, fresh_ns = changed.sample
    side = ("right", "left")[hand]
    if outside is not None:
        if not outside(solver.forward(q)[hand, :3, 3]):
            # The old approval cannot authorize a different pose.
            raise ReviewPoseChanged(q, fresh_ns)
        if not grasp_review_enabled(job):
            raise GraspNotConverged(f"{target}の再確認前に自動復帰がOFFになりました")
    if visual_decision(job, motion, side, target, action, fresh_ns, previous_ns=stamp) != "can_continue":
        raise GraspNotConverged(f"{target}の姿勢変化後に続行許可が得られませんでした")
    return held_after_review(motion, config, solver, hand, solver.forward(q)[hand])


def adjust_grip_once(job, motion, config, solver, hand, label, pose, stamp, goal, *, guard=None, feedback_guard=None):
    if feedback_guard is None:
        feedback_guard = guard
    """Offer Qwen only small horizontal moves toward this grasp, then review again."""
    from .bowl_placement import limit_palm_clock
    from .kettle_return import fresh_feedback, settle_settings
    blocked = GraspNotConverged(f"{label}の補正または補正後の把持を確認できません")
    if not job.get("step") or not job.get("run_id"):
        raise blocked
    switch = step_dir(job).parent / "auto-recovery.json"
    if job.get("mode") != "live" or not switch.is_file() or read(switch) is not True:
        raise blocked
    side = ("right", "left")[hand]
    arm = ARM_INDICES[hand]
    error = np.asarray(goal) - pose[:3, 3]
    start = np.asarray(motion.last_receipt["command"], float)
    sent = solver.forward(start)[hand]
    if (not np.isfinite(error).all() or np.linalg.norm(error) > .045
            or np.linalg.norm(sent[:3, 3]-pose[:3, 3]) > .005):
        raise blocked
    choices = {}
    for axis, names in enumerate((("後ろ", "前"), ("右", "左"))):
        if abs(error[axis]) < .002:
            continue
        shift = np.zeros(3)
        shift[axis] = np.clip(.25*error[axis], -.003, .003)
        target = sent.copy()
        target[:3, 3] += shift
        try:
            solution = solver.solve(target, start, start, hand, position_tolerance_m=.0003)[0]
        except IKError:
            continue
        u = np.linspace(0., 1., 26)
        rows = np.tile(start, (len(u), 1))
        rows[:, arm] += smoothstep(u)[:, None]*(solution[arm]-start[arm])
        if not np.isfinite(rows).all() or np.max(abs(rows[-1]-start)) > .05:
            continue
        poses = np.stack([solver.forward(q)[hand] for q in rows])
        delta = poses[:, :3, 3] - sent[:3, 3]
        if (not np.isfinite(poses).all() or np.linalg.norm(delta[-1]-shift) > .0003
                or np.linalg.norm(np.diff(delta, axis=0), axis=1).sum() > .003 + 1e-9
                or np.max(abs(delta[:, 2])) > .0003
                or np.max(Rotation.from_matrix(poses[:, :3, :3] @ sent[:3, :3].T).magnitude()) > .01):
            continue
        if guard:
            for row in rows:
                guard(row)
        choices[names[int(shift[axis] > 0)]] = rows
    if not choices:
        raise blocked

    def views_after(after):
        motion.check()
        views = job.ask("observe-recovery-views", side=side, after_ns=after)
        if min(views.get("front_ns", 0), views.get("wrist_ns", 0)) <= after:
            raise ObservationUnavailable("把持補正の画像が古くなっています")
        return views

    selection = job.ask("classify-grasp-offset", side=side, target=label, directions=list(choices),
                        views=views_after(stamp))
    direction = selection.get("direction")
    if not isinstance(direction, str) or direction not in choices:
        raise blocked
    rows = choices[direction]
    q, _ = held_after_review(motion, config, solver, hand, pose)
    if feedback_guard:
        feedback_guard(q)
    if (read(switch) is not True
            or np.linalg.norm(solver.forward(q)[hand, :3, 3] - pose[:3, 3]) > .0005):
        raise blocked
    clock = limit_palm_clock(rows, u*.5, solver, hand, .012, .15)
    motion.check()
    log = dict(side=side, target=label, direction=direction, reason=selection.get("reason"),
               observed_ns=stamp, approved=False)
    artifact = step_dir(job)/"visual-grasp-correction.json"
    write(artifact, log)
    motion.check()
    motion.segment("visual_grasp_correction", rows, clock)
    gate = GraspConvergence(dict(config["grasp_control"], settled_spread_m=.0005), None, config["execution"]["command_hz"])
    for q, stamp in fresh_feedback(motion, settle_settings(motion, config["execution"])):
        actual = solver.forward(q)[hand]
        if gate.update(stamp, actual[:3, 3], rotation=actual[:3, :3])["converged"]:
            break
    else:
        raise ObservationUnavailable("把持補正後の静止を確認できません")
    if feedback_guard:
        feedback_guard(q)
    preview.residual_warning(motion, stamp, label + "の把持補正",
        ("位置差", np.linalg.norm(np.asarray(goal)-actual[:3, 3])*1000,
         config["grasp_control"].get("settled_radius_m", .005)*1000, "mm"))
    answer = job.ask("classify-grasp-offset", side=side, target=label, views=views_after(stamp),
                     next_action="補正後、今の位置で指を閉じて把持。対象が指の間にある場合のみ承認")
    if answer.get("approved") is not True:
        raise blocked
    sample = held_after_review(motion, config, solver, hand, actual)
    if read(switch) is not True:
        raise blocked
    if feedback_guard:
        feedback_guard(sample[0])
    write(artifact, dict(log, approved=True, measured_ns=sample[1]))
    return sample


def hold_for_grip(path, start, hand, end):
    """Replay only the grasping fingers, then smoothly rejoin the lift."""
    if not 0 < end < len(path):
        raise ValueError("握り込み区間が不正です")
    fixed = np.ones(path.shape[1], dtype=bool)
    fixed[7:19] = hand == 1
    fixed[26:38] = hand == 0
    delta = np.asarray(start)[fixed] - path[end, fixed]
    path[:end+1, fixed] = np.asarray(start)[fixed]
    if end+1 < len(path):
        decay = 1. - smoothstep(np.linspace(0., 1., len(path)-end))
        path[end+1:, fixed] += decay[1:, None] * delta


def wait_for_grasp(job, motion, config, spec, solver, hand, goal, name, *, feedback_guard=None):
    """Only new measured poses after the last receipt can complete the handoff."""
    from .kettle_return import fresh_feedback, settle_settings, live_settle
    control = config["grasp_control"]
    execution = config["execution"]
    rules = dict(control, settled_radius_m=spec.get("tracking_tolerance_m", control["settled_radius_m"]))
    if name in ("chakin", "chasen") and live_settle(motion, execution):
        dp = config.get(name + "_dp3", {})
        rules.update(dp.get("stationary_closure", {}))
        rules["settled_radius_m"] = dp.get("closure_tolerance_m", rules["settled_radius_m"])
    if spec.get("stationary_near_goal"):
        from .chasen_live import CUP_STILL_SPREAD
        rules["settled_spread_m"] = CUP_STILL_SPREAD
    label = GRASP_NAMES.get(name, "茶碗")
    gate = GraspConvergence(rules, goal, execution["command_hz"])
    for measured, stamp in fresh_feedback(motion, settle_settings(motion, execution)):
        pose = solver.forward(measured)[hand]
        check = gate.update(stamp, pose[:3, 3], rotation=pose[:3, :3])
        error = check["distance_m"]
        preview.convergence(motion, stamp, error, gate.radius, final=check["converged"])
        if check["converged"]:
            motion.check()
            if feedback_guard:
                feedback_guard(measured)
            if preview.residual_warning(motion, stamp, label + "把持", ("位置差", error*1000, gate.radius*1000, "mm")):
                motion.hold_grip_ns = stamp
            return measured, stamp
    raise ObservationUnavailable(f"{label}の把持前に掌の静止を確認できませんでした")


def caddy_shift(config, shot, mode):
    lid = np.asarray(shot["xyz_m"], float)
    if mode != "live" or not config.get("caddy_arm_reference", {}).get("tray_centerline"):
        return .050 - lid[1]
    tray = np.asarray(shot.get("quality", {}).get("tray_center_xyz_m"), float)
    if (tray.shape != (3,) or not np.isfinite(tray).all() or
            np.linalg.norm(tray[:2] - lid[:2]) > .18):
        raise ObservationUnavailable("棗と丸盆の中心位置を確認できません")
    return float(tray[1] - lid[1])


def check_caddy_elbow(rows):
    # The live elbow stopped at extension while the unconstrained IK crossed zero.
    elbow = np.asarray(rows)[:, KAINA_COMMAND_NAMES.index("right_elbow")]
    if np.any(elbow > 0):
        raise GraspNotConverged(
            f"棗の搬送で右肘が伸展限界を超えるため送信を停止しました（最大{np.rad2deg(elbow.max()):.1f}°）")


def caddy_lift_section(commands, times, start, blend, solver, lateral_shift, *, lift_height_m=.040, lift_end=2., traverse_end=7.):
    """Carry the lid onto the selected centerline while preserving pickup depth and orientation."""
    elapsed = times - times[0]
    if elapsed[-1] <= traverse_end:
        raise ValueError("棗の持ち上げ・水平移動・下降に必要な区間がありません")
    section = rejoin_section(commands, start, blend)
    arm = ARM_INDICES[0]
    pickup = solver.forward(start)[0]
    # Reserve the final centimetre of descent for the existing feedback-checked lower.
    lift = lift_height_m * smoothstep(np.clip(elapsed / lift_end, 0., 1.))
    lateral = np.zeros_like(elapsed)
    if lateral_shift:
        lateral = lateral_shift * smoothstep(np.clip((elapsed - lift_end) / (traverse_end - lift_end), 0., 1.))
    descent = (lift_height_m - .010) * smoothstep(np.clip((elapsed - traverse_end) / (elapsed[-1] - traverse_end), 0., 1.))
    for i in range(1, len(section)):
        goal = pickup.copy()
        goal[1, 3] += lateral[i]
        goal[2, 3] += lift[i] - descent[i]
        solved, _ = solver.solve(goal, section[i-1], section[i-1], 0, position_tolerance_m=.0003)
        section[i, arm] = solved[arm]
    return section


def caddy_open_thumb(source):
    if source is None:
        return None
    if "caddy_preopen_thumb_sample" in source:
        sample = source["caddy_preopen_thumb_sample"]
        names = ("mpa", "mpf", "cm")
    elif "caddy_preopen_mpa_sample" in source:
        sample = source["caddy_preopen_mpa_sample"]
        names = ("mpa",)
    else:
        return None
    joints = [KAINA_COMMAND_NAMES.index("right_thumb_" + name) for name in names]
    raw = taught.asset({"reference": source}, "trajectory.npz")["commands"]
    angles = raw[sample, joints].copy()
    if "caddy_closed_mpa_sample" in source:
        angles[names.index("mpa")] = raw[source["caddy_closed_mpa_sample"], KAINA_COMMAND_NAMES.index("right_thumb_mpa")]
    return joints, angles


def play_caddy(job, config, rule, motion, commands, times, palms, first, last, start, *, pick_source=None):
    from .bowl_placement import confirm_recorded_palm

    ik = config["ik"]
    if job["mode"] == "live" and first == rule["carry_frame"]:
        limits = dict(ik.get("command_joint_limits_rad", {}))
        lo, hi = limits.get("right_elbow", (-3.14, 0.))
        limits["right_elbow"] = (lo, min(hi, 0.))
        ik = dict(ik, command_joint_limits_rad=limits)
    solver = TablePinocchioIK(np.eye(4), ik)
    blend = config["rejoin_frames"]
    spec = dict(rule, reference_object_xyz_m=rule["lid_xyz_m"])

    def grip_point(pose):
        return pose[..., :3, 3] + pose[..., :3, :3] @ palm_offset

    def tracking_points(q):
        if palm_landmark:
            return grip_point(solver.forward(q)[0])[None, :]
        if index_midpoint:
            return solver.right_index_ee_midpoint(q)[None, :]
        return solver.right_fingertips(q)

    def command_point(q):
        return tracking_points(q).mean(axis=0) if use_tips else grip_point(solver.forward(q)[0])

    def tip_targets(ticks):
        flat = recorded_tips.reshape(len(recorded_tips), -1)
        return np.stack([np.interp(ticks, np.arange(len(flat)), axis) for axis in flat.T], axis=-1).reshape(-1, recorded_tips.shape[1], 3)

    def fit_tips(path, clock, knots, begin, start, shift):
        from scipy.optimize import least_squares
        ticks = np.interp(begin, *np.asarray(pick_source["frame_pairs"]).T) + clock * pick_source["fps"]
        targets = tip_targets(ticks) + shift
        join = 1. - smoothstep(np.clip(clock / clock[knots[min(blend, len(knots)-1)]], 0., 1.))
        targets += join[:, None, None] * (tracking_points(start) - targets[0])
        path[0, :7] = start[:7]
        bounds = np.array([solver.command_limits.get(j, (-3.14, 3.14)) for j in range(7)]).T
        for i in range(1, len(path)):
            row = path[i].copy()
            previous = path[i-1, :7]
            # Fingers keep their commanded shape. Solve the rigid palm transform
            # against the selected landmarks.
            palm = solver.forward(row)[0]
            local = (tracking_points(row) - palm[:3, 3]) @ palm[:3, :3]
            def residual(arm):
                row[:7] = arm
                pose = solver.forward(row)[0]
                errors = local @ pose[:3, :3].T + pose[:3, 3] - targets[i]
                if index_midpoint or palm_landmark:
                    orientation = Rotation.from_matrix(palm[:3, :3] @ pose[:3, :3].T).as_rotvec()
                    errors = np.r_[errors.ravel(), .008 * orientation]
                return np.r_[errors.ravel(), .002 * (arm-previous), .003 * (arm[6]-path[i, 6])]
            fit = least_squares(residual, np.clip(previous, *bounds), bounds=bounds)
            path[i, :7] = fit.x

    from . import vs12
    use_vs = vs12.enabled(job, config, "caddy")
    vs_target = None
    hold_caddy = False
    caddy_frame = None
    def play(begin, end, start, command_shift, closure_guard=None):
        if pick_source:
            recording = taught.recorded_playback(pick_source, commands, begin, end)
            path, _, knots = recording
            rows = path[knots]
            if not use_vs and not hold_caddy and np.any(command_shift):
                poses = np.stack([solver.forward(q) for q in rows])
                rows = retarget_grasp_section(rows, poses, begin, start, spec, command_shift, blend, solver)
            path, clock, knots = recording_path(pick_source, commands, times, begin, rows, start, blend, recording=recording)
            if preopen is not None and closure_guard is None:
                path[:, thumb_joints] = open_angles
            if wrist_yaw is not None:
                # The yaw axis passes through the palm origin. Blend from the actual handoff command.
                transition = clock[knots[min(blend, len(knots)-1)]]
                u = np.clip(clock / transition, 0., 1.)
                path[:, cup_wrist.YAW] = start[cup_wrist.YAW] + (wrist_yaw-start[cup_wrist.YAW])*u*u*(3-2*u)
            if use_tips and vs_target is None and not hold_caddy:
                fit_tips(path, clock, knots, begin, start, command_shift)
            if use_midpoint:
                first_sample = np.interp(begin, *np.asarray(pick_source["frame_pairs"]).T)
                ticks = first_sample + clock * pick_source["fps"]
                points = np.column_stack([np.interp(ticks, np.arange(len(axis)), axis) for axis in recorded_points.T])
                points += command_shift
                join = 1. - smoothstep(np.clip(clock / clock[knots[min(blend, len(knots)-1)]], 0., 1.))
                points += join[:, None] * (grip_point(solver.forward(start)[0]) - points[0])
                from scipy.optimize import least_squares
                free = ARM_INDICES[0]
                bounds = np.array([solver.command_limits.get(j, (-3.14, 3.14)) for j in free]).T
                for i in range(1, len(path)):
                    row = path[i].copy()
                    reference = solver.forward(row)[0]
                    previous = path[i-1, free]
                    def residual(angles):
                        row[free] = angles
                        pose = solver.forward(row)[0]
                        orientation = Rotation.from_matrix(reference[:3, :3] @ pose[:3, :3].T).as_rotvec()
                        return np.r_[grip_point(pose) - points[i], .008 * orientation,
                                     .006 * (row[cup_wrist.YAW]-path[i, cup_wrist.YAW]), .001 * (angles-previous)]
                    fit = least_squares(residual, np.clip(previous, *bounds), bounds=bounds)
                    if np.linalg.norm(residual(fit.x)[:3]) > .002:
                        raise GraspNotConverged(f"棗の把持基準点に右手を合わせられません（録画 {ticks[i]:.0f}、位置差 {1000*np.linalg.norm(residual(fit.x)[:3]):.1f} mm）")
                    path[i, free] = fit.x
                path[0, :7] = start[:7]
            if closure_guard is not None:
                # Targets come from measured teaching joints, independent of arm command compensation.
                measured = taught.asset({"reference": pick_source}, "trajectory.npz")["commands"]
                sample = rule["grasp_source_frame"]
                grip = closure["grip_sample"]
                hold = np.searchsorted(clock, (grip - sample) / pick_source["fps"] - 1e-9)
                path[hold:, RIGHT_FINGERS] = measured[grip, RIGHT_FINGERS]
                if "caddy_closed_mpa_sample" in pick_source:
                    mpa = KAINA_COMMAND_NAMES.index("right_thumb_mpa")
                    path[:, mpa] = measured[pick_source["caddy_closed_mpa_sample"], mpa]
                if closure.get("handoff_at_grip"):
                    path, clock = path[:hold+1], clock[:hold+1]
                    knots = knots[knots <= hold]
                sample_times = np.arange(len(measured)-sample) / pick_source["fps"]
                xyz = np.stack([solver.forward(q)[0, :3, 3] for q in measured[sample:]])
                if use_midpoint:
                    xyz = recorded_points[sample:].copy()
                    closure_guard["thumb_index_midpoint"] = True
                xyz += lid - reference_lid
                targets = np.column_stack([np.interp(clock, sample_times, axis) for axis in xyz.T])
                if use_tips:
                    tracked = tip_targets(sample + clock * pick_source["fps"]) + lid - reference_lid
                    if recorded_lid:
                        closure_guard.update(lid_in_palm_m=palm_offset.tolist(), targets_xyz_m=tracked[:, 0].tolist())
                    elif recorded_ee:
                        closure_guard.update(tracking_point="ee", targets_xyz_m=tracked[:, 0].tolist())
                    elif index_midpoint:
                        closure_guard.update(index_ee_midpoint=True, targets_xyz_m=tracked[:, 0].tolist())
                    else:
                        closure_guard["fingertips_xyz_m"] = tracked.tolist()
                else:
                    closure_guard["targets_xyz_m"] = targets.tolist()
                if hold_caddy:
                    hold_for_grip(path, start, 0, hold)
                    if caddy_frame is not None and (recording := config["caddy_dp3"].get("finger_recording")):
                        path, clock, knots = catchreal_fingers.replay(
                            job, "caddy", recording, start, path, clock, knots, hold, hold_arm=True)
                    closure_guard.clear()
                    closure_guard.update(tolerance_m=closure["position_tolerance_m"], tracking_point="ee",
                                         targets_xyz_m=[approved_ee.tolist()] * len(path))
                elif vs_target is not None:
                    path[:, ARM_INDICES[0]] = start[ARM_INDICES[0]]
                    closure_guard.update(tracking_point="ee", targets_xyz_m=[vs_target.tolist()] * len(path))
                elif caddy_frame is not None and (recording := config["caddy_dp3"].get("finger_recording")):
                    path, clock, knots = catchreal_fingers.replay(
                        job, "caddy", recording, start, path, clock, knots, hold, ee_guard=closure_guard,
                        solver=solver, frame=caddy_frame)
                motion.segment("caddy_finger_closure", path, clock, first_frame=begin, preview_indices=knots,
                               caddy_guard=closure_guard)
            elif use_vs:
                return vs12.approach(job, config, motion, solver, "caddy", shot, path, clock, begin, knots)[0]
            elif caddy_frame is not None:
                target = recorded_tips[rule["grasp_source_frame"],0] + lid - reference_lid
                chasen_live.guided_right_reach(job, config, motion, solver, shot, caddy_frame,
                                               path, clock, begin, knots, target, "caddy")
                if config["caddy_dp3"].get("endpoint_only"):
                    return target.copy()
            else:
                motion.segment("taught_reference", path, clock, first_frame=begin, preview_indices=knots)
            return
        rows = retarget_grasp_section(commands[begin:end+1], palms[begin:end+1], begin, start, spec,
                                      command_shift, blend, solver)
        motion.segment("taught_reference", rejoin_section(rows, start, blend), times[begin:end+1], first_frame=begin)

    closure = (pick_source or {}).get("caddy_closure")
    wrist_yaw = np.deg2rad(closure["wrist_yaw_degrees"]) if closure and "wrist_yaw_degrees" in closure else None
    index_midpoint = bool(closure and closure.get("index_ee_midpoint"))
    recorded_lid = bool(closure and closure.get("recorded_lid_in_palm"))
    recorded_ee = bool(closure and "recorded_ee_left_m" in closure)
    palm_landmark = recorded_lid or recorded_ee
    use_midpoint = closure and closure.get("thumb_index_midpoint")
    palm_offset = solver.right_grip_midpoint_offset() if use_midpoint else np.zeros(3)
    use_tips = palm_landmark or index_midpoint or (closure and closure.get("three_fingertips"))
    tracking_name = "index_ee_midpoint" if index_midpoint else "three_fingertips"
    if recorded_ee:
        tracking_name = "ee"
    if recorded_lid:
        tracking_name = "recorded_lid_in_palm"
    if use_tips:
        teaching = taught.asset({"reference": pick_source}, "trajectory.npz")["commands"]
        if recorded_lid:
            grip_pose = solver.forward(teaching[closure["grip_sample"]])[0]
            palm_offset = grip_pose[:3, :3].T @ (np.asarray(rule["lid_xyz_m"]) - grip_pose[:3, 3])
        reference_fingers = teaching.copy()
        # Before closure the requested open thumb differs from the recorded posture.
        if open_thumb := caddy_open_thumb(pick_source):
            joints, angles = open_thumb
            reference_fingers[:rule["grasp_source_frame"]+1, joints] = angles
        recorded_tips = np.stack([tracking_points(q) for q in reference_fingers])
        if recorded_ee:
            recorded_tips[..., 1] += closure["recorded_ee_left_m"]
        if recorded_ee and (lift := pick_source.get("caddy_approach_lift")):
            contact = rule["grasp_source_frame"]
            remaining = contact - np.arange(contact)
            weight = smoothstep(np.clip(remaining / lift["fade_samples"], 0., 1.))
            recorded_tips[:contact, 0, 2] += lift["height_m"] * weight
    if use_midpoint:
        teaching = taught.asset({"reference": pick_source}, "trajectory.npz")["commands"]
        recorded_points = np.stack([grip_point(solver.forward(q)[0]) for q in teaching])
    closure_guard = None
    preopen = caddy_open_thumb(pick_source)
    picking = first == rule["approach_frame"]
    begin = first
    if picking:
        sent_ns = job["inputs"]["last_motion_receipt"]["sent_ns"]
        if preopen is not None:
            from .cup_fingers import wait_for_thumb
            thumb_joints, open_angles = preopen
            if np.any(np.abs(start[thumb_joints] - open_angles) > 1e-6):
                clock = np.linspace(0., 1., config["execution"]["command_hz"] + 1)
                prep = np.tile(start, (len(clock), 1))
                prep[:, thumb_joints] += smoothstep(clock)[:, None] * (open_angles - start[thumb_joints])
                motion.segment("caddy_preopen_thumb", prep, clock)
                start = np.asarray(motion.last_receipt["command"])
                sent_ns = motion.last_receipt["sent_ns"]
            if job["mode"] == "live":
                tolerances = np.full(len(thumb_joints), np.deg2rad(5.))
                mpa = KAINA_COMMAND_NAMES.index("right_thumb_mpa")
                tolerances[thumb_joints.index(mpa)] = np.deg2rad(pick_source.get("caddy_start_mpa_tolerance_deg", 5.))
                wait_for_thumb(motion, config["execution"], thumb_joints, open_angles, tolerances,
                               "棗に接近する前の右親指",
                               after_ns=sent_ns)
        reference_lid = np.asarray(rule["lid_xyz_m"])
        if job["mode"] == "live":
            if (recorded_ee and config.get("caddy_dp3", {}).get("mode") == "live"
                    and not getattr(job, "uses_startup_scene", False)):
                from . import chasen_live
                shot, caddy_frame = chasen_live.initial(job, solver, sent_ns, "caddy", config=config)
            else:
                shot = taught.observe_tool(job, config, "caddy", sent_ns)
            command_shift = taught.object_offset(config, "caddy", spec, shot, job["run_id"])
        else:
            shot = dict(target="caddy", side=rule["side"], landmark=rule["landmark"], frame=config["ee_frame"],
                        run_id=job["run_id"], source="teaching", xyz_m=rule["lid_xyz_m"])
            command_shift = np.zeros(3)
        caddy_shift(config, shot, job["mode"])  # Validate the destination before grasping.
        lid = np.asarray(shot["xyz_m"])
        contact = rule["grasp_frame"]
        checkpoints = [contact]
        if use_vs and not (recorded_ee and closure.get("handoff_at_grip")):
            raise ValueError("棗の12次元VSには掌基準の握り込み教示が必要です")
        if not use_vs and caddy_frame is None and (pick_source or config.get("caddy_arm_reference")):
            entry = first + first_entry(palms[first:contact+1, 0, :3, 3], rule["measured_palm_xyz_m"],
                                        config["grasp_control"]["entry_radius_m"])
            if first < entry < contact:
                checkpoints.insert(0, entry)
        checks = []
        for end in checkpoints:
            vs_check = play(begin, end, start, command_shift)
            if use_vs:
                hold_caddy = bool(vs_check.get("warning") or vs_check.get("qwen_approved"))
                approved_ee = np.asarray(vs_check["measured_xyz_m"])
                vs_target = np.asarray(vs_check["target_xyz_m"])
                checks.append(dict(vs_check, frame=end, reference_ee_from_lid_m=(vs_target-lid).tolist(),
                                   measured_ee_from_lid_m=(np.asarray(vs_check["measured_xyz_m"])-lid).tolist()))
                start = np.asarray(motion.last_receipt["command"])
                closure_guard = dict(tolerance_m=closure["position_tolerance_m"])
                begin = end
                continue
            sent = command_point(motion.last_receipt["command"])
            goal = palms[end, 0].copy()
            if wrist_yaw is not None:
                reference = commands[end].copy()
                reference[cup_wrist.YAW] = wrist_yaw
                goal[:3, :3] = solver.forward(reference)[0, :3, :3]
            relative = np.asarray(rule["palm_from_lid_m"]) if end == contact else goal[:3, 3] - reference_lid
            if use_midpoint:
                tick = np.interp(end, *np.asarray(pick_source["frame_pairs"]).T)
                relative = np.array([np.interp(tick, np.arange(len(axis)), axis) for axis in recorded_points.T]) - reference_lid
            finger_goals = None
            if use_tips:
                tick = np.interp(end, *np.asarray(pick_source["frame_pairs"]).T)
                finger_goals = tip_targets(tick)[0] + lid - reference_lid
                relative = finger_goals.mean(axis=0) - lid
            if caddy_frame is not None and vs_check is not None:
                # Confirm the EE against the predicted endpoint, keeping the lid fixed.
                relative = vs_check - lid
                source = config["caddy_dp3"].get("finger_recording", {})
                if "wrist_sha256" in source:
                    goal[:3, :3] = catchreal_fingers.wrist(source, caddy_frame)[1][0]
            goal[:3, 3] = lid + relative
            def record_direction(history):
                toward = lid[:2] - goal[:2, 3]
                length = np.linalg.norm(toward)
                rows = []
                for row in history:
                    delta = np.asarray(row["measured_xyz_m"]) - goal[:3, 3]
                    record = dict(row, error_xyz_m=delta.tolist(), up_m=float(delta[2]))
                    if length > 1e-6:
                        x, y = toward / length
                        record.update(toward_lid_m=float(delta[:2] @ [x, y]),
                                      left_m=float(delta[:2] @ [-y, x]))
                    rows.append(record)
                write(step_dir(job) / f"caddy-check-{end}.json",
                      dict(frame=end, tracking_point=tracking_name if use_tips else "thumb_index_base_midpoint" if use_midpoint else "palm",
                           stage="closure" if end == contact else "approach",
                           lid_observation=shot, attempts=rows))

            tolerance = config["caddy_grasp"].get("ee_position_tolerance_m", rule["tracking_tolerance_m"])
            if pick_source and end != contact:
                tolerance = pick_source.get("approach_position_tolerance_m", tolerance)
            if closure and end == contact:
                tolerance = closure["position_tolerance_m"] if palm_landmark else min(tolerance, closure["position_tolerance_m"])
                closure_guard = dict(tolerance_m=closure["position_tolerance_m"])
            check = confirm_recorded_palm(motion, config, solver, 0, goal, tolerance,
                                          "caddy_grasp_align", "棗の把持" if end == contact else "棗への接近",
                                          vertical_tolerance=(config["caddy_grasp"].get("approach_vertical_tolerance_m")
                                                              if end != contact else None),
                                          hold_joint=cup_wrist.YAW if wrist_yaw is not None else None,
                                          max_corrections=2 if closure_guard else 1,
                                          max_correction_m=rule["max_correction_m"], on_check=record_direction,
                                          palm_offset=palm_offset if use_midpoint or recorded_lid else None, finger_goals=None if palm_landmark else finger_goals, index_midpoint=index_midpoint)
            if end == contact and (check.get("warning") or check.get("qwen_approved")) and recorded_ee:
                hold_caddy = True
                approved_ee = np.asarray(check["measured_xyz_m"])
            # Offsets in this report use the same landmark as the convergence test.
            landmark = tracking_name if index_midpoint or palm_landmark else "fingertip_centroid" if use_tips else "midpoint" if use_midpoint else "ee"
            checks.append(dict(check, frame=end, **{f"reference_{landmark}_from_lid_m": relative.tolist(),
                          f"measured_{landmark}_from_lid_m": (np.asarray(check["measured_xyz_m"])-lid).tolist()}))
            start = np.asarray(motion.last_receipt["command"])
            # Carry only the feedback correction into the following arm commands. The lid stays fixed.
            command_shift += command_point(start) - sent
            begin = end
        play(begin, last, start, command_shift, closure_guard)
    else:
        release = config["caddy_grasp"]["released_frame"] - first
        rows = commands[first:last+1].copy()
        clock = times[first:first+release+1]
        phases = {}
        lateral_shift = caddy_shift(config, job["inputs"]["fixed_caddy"], job["mode"])
        carry = config.get("caddy_arm_reference", {})
        lift_height = carry.get("lift_height_m", .040)
        speed = carry.get("carry_speed_m_s")
        if speed:
            # Quintic smoothstep reaches 1.875 times its mean speed.
            lift_end = 1.875 * lift_height / speed
            traverse_end = lift_end + 1.875 * abs(lateral_shift) / speed
            duration = traverse_end + 1.875 * (lift_height - .010) / speed
            clock = (clock - clock[0]) * (duration / (clock[-1] - clock[0]))
            phases = dict(lift_end=lift_end, traverse_end=traverse_end)
        rows[:release+1] = caddy_lift_section(rows[:release+1], clock, start, blend, solver, lateral_shift,
                                               lift_height_m=lift_height, **phases)
        rows[:release+1, RIGHT_FINGERS] = start[RIGHT_FINGERS]
        from .kettle_return import limited_times
        joint_speed = config["execution"].get("max_speed_rad_s")
        if job["mode"] == "live":
            # Near extension, even a slow vertical lift can require rapid elbow motion.
            joint_speed = min(.45, joint_speed) if joint_speed is not None else .45
            # Row zero is the previous receipt, not a new IK target.
            check_caddy_elbow(rows[1:release+1])
        if speed or job["mode"] == "live":
            clock = limited_times(rows[:release+1], clock, joint_speed)
        motion.segment("taught_reference", rows[:release+1], clock, first_frame=first)
        if release < len(rows)-1:
            from . import bowl_placement
            measured = next(bowl_placement.fresh_feedback(motion, config["execution"]), None)
            if measured is None:
                raise ObservationUnavailable("棗を下ろす前の右掌の実測がありません")
            measured_goal = solver.forward(measured[0])[0].copy()
            measured_goal[2, 3] -= .010
            held = np.asarray(motion.last_receipt["command"])
            pose = solver.forward(held)[0].copy()
            lower = np.tile(held, (11, 1))
            for i, weight in enumerate(smoothstep(np.linspace(0., 1., len(lower)))[1:], 1):
                goal = pose.copy()
                goal[2, 3] -= .010 * weight
                lower[i], _ = solver.solve(goal, held, lower[i-1], 0, position_tolerance_m=.0003)
            if job["mode"] == "live":
                check_caddy_elbow(lower[1:])
            lower_clock = np.linspace(0., 1., len(lower))
            if job["mode"] == "live":
                lower_clock = limited_times(lower, lower_clock, joint_speed)
            motion.segment("caddy_lower", lower, lower_clock)
            confirm_recorded_palm(motion, config, solver, 0, measured_goal, .015, "caddy_lower", "棗の下降",
                                  vertical_tolerance=.009, max_corrections=0)
            opening = np.tile(motion.last_receipt["command"], (11, 1))
            weight = smoothstep(np.linspace(0., 1., len(opening)))[:, None]
            opening[:, RIGHT_FINGERS] += weight * (rows[-1, RIGHT_FINGERS] - held[RIGHT_FINGERS])
            motion.segment("caddy_open", opening, np.linspace(0., 1., len(opening)))
            retreat = rejoin_section(commands[first+release:last+1], opening[-1], len(rows)-release-1)
            retreat[:, RIGHT_FINGERS] = rows[-1, RIGHT_FINGERS]
            retreat_clock = times[first+release:last+1] - times[first+release]
            retreat_clock *= max(1., 3. / retreat_clock[-1])
            motion.segment("caddy_retreat", retreat, retreat_clock, first_frame=first+release)
    result = boundary_result(job, motion, first, last, "last_motion")
    if not picking:
        result["caddy_lateral_shift_m"] = lateral_shift
    if picking:
        if pick_source:
            result["caddy_pick_reference"] = dict(session=rule["session"], episode=rule["episode"],
                                                  bundle_sha256=pick_source["bundle_sha256"])
            if closure_guard is not None:
                last_arm_xyz = solver.forward(motion.last_receipt["command"])[0, :3, 3]
                raw = taught.asset({"reference": pick_source}, "trajectory.npz")["commands"]
                terminal = closure["grip_sample"] if closure.get("handoff_at_grip") else -1
                command_shift = last_arm_xyz - solver.forward(raw[terminal])[0, :3, 3]
                result["caddy_pick_reference"]["grip_sample"] = closure["grip_sample"]
                grip_target = grip_point(solver.forward(raw[closure["grip_sample"]])[0]) + lid - reference_lid
                if use_tips:
                    tips = recorded_tips[terminal] + lid - reference_lid
                    grip_target = vs_target if vs_target is not None else tips.mean(axis=0)
                    result["caddy_pick_reference"]["tracking_point"] = tracking_name
                    if recorded_lid:
                        result["caddy_pick_reference"]["lid_in_palm_m"] = palm_offset.tolist()
                    key = "ee_target_xyz_m" if recorded_ee else "lid_target_xyz_m" if recorded_lid else "index_ee_midpoint_xyz_m" if index_midpoint else "fingertips_xyz_m"
                    result["caddy_pick_reference"][key] = grip_target.tolist() if index_midpoint or palm_landmark else tips.tolist()
                if use_midpoint:
                    result["caddy_pick_reference"]["tracking_point"] = "thumb_index_base_midpoint"
            if job["mode"] == "live":
                # The carry uses the original ceremony's lid as its XY origin.
                carry_lid = np.asarray(taught.ceremony_caddy_reference(config)["lid_xyz_m"])
                command_shift += taught.motion_anchor_xyz(config, "caddy", reference_lid, carry_lid) - carry_lid
        result["caddy_checks"] = checks
        result["outputs"].update(fixed_caddy=shot, caddy_lift_offset_m=command_shift.tolist(),
                                 caddy_grasp_target_m=grip_target.tolist() if closure_guard is not None else checks[-1]["target_xyz_m"])
    return result


def play_ik_grasp(job, config, motion, section, times, first, last, right_grasp, object_outputs=None, *, cloth_frame=None):
    from . import utensil_feedback
    from policies.reference_replay.pick_place_phases import FINGER_JOINTS

    name = job["args"]["ik_grasp"]
    spec = grasp_window(taught.grasp_profile(config, "live"), name, taught.ROOT)
    hand = ("right", "left").index(spec["side"])
    contact = spec["grasp_frame"]
    opened = spec["preclosure_frame"]-first
    approach = section[:contact-first+1].copy()
    fingers = FINGER_JOINTS.reshape(2, -1)[hand]
    approach[opened:, fingers] = approach[opened, fingers]
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    continuation = section[contact-first:].copy()
    from . import vs12
    use_vs = name == "chakin" and vs12.enabled(job, config, name)
    if use_vs:
        check, measured, stamp = vs12.approach(job, config, motion, solver, name, object_outputs["fixed_chakin"],
                                           approach, times[first:contact+1], first, None)
    elif cloth_frame is not None:
        from . import chasen_live
        goal = solver.forward(approach[-1])[hand,:3,3]
        cloth_result = chasen_live.guided_right_reach(job, config, motion, solver, object_outputs["fixed_chakin"],
                                       cloth_frame, approach, times[first:contact+1], first, None, goal, name)
        cloth_rule = config["chakin_dp3"]
        minimum = cloth_rule["min_ee_height_m"]
        feedback_floor = chasen_live.closure_height(cloth_rule, "normal")
        pinch_floor = minimum - cloth_rule.get("pinch_height_allowance_m", 0.)
        def feedback_height(row):
            height = chasen_live.ee_height(solver.forward(row)[hand, :3, 3], cloth_frame)
            if not np.isfinite(height):
                raise ObservationUnavailable("茶巾把持直前の右EE高さが不正です")
            return height
        if cloth_result == "stable_prediction":
            measured, stamp = chasen_live.stationary_feedback(config, motion, solver, hand, name, goal)
        else:
            measured, stamp = wait_for_grasp(job, motion, config, spec, solver, hand, goal, name,
                                             feedback_guard=feedback_height)
        height = feedback_height(measured)
        held_low = job["mode"] == "live" and feedback_height(np.asarray(motion.last_receipt["command"])) < minimum
        if height < feedback_floor or held_low:
            if cloth_result != "stable_prediction":
                hold = getattr(motion, "hold_grip_ns", None) == stamp
                measured, stamp = chasen_live.stationary_feedback(config, motion, solver, hand, name, goal)
                height = feedback_height(measured)
                if hold:
                    motion.hold_grip_ns = stamp
            held_low = held_low or (job["mode"] == "live" and height < feedback_floor)
            if height < feedback_floor:
                warn_grip_height(job, name, height, feedback_floor, stamp)
            elif held_low:
                message = "警告：茶巾の把持指令が高さの目安を下回ったため、静止を確認した位置で腕を固定し、指だけで握ります。"
                logging.warning("%s", message)
                recovery_notice(job, message)
            motion.check()
    elif utensil_feedback.enabled(job, config, name):
        key = "fixed_" + name
        (measured, stamp), object_outputs[key], offset = utensil_feedback.approach(
            job, config, motion, solver, name, spec, object_outputs[key], approach, times[first:contact+1], first)
        continuation = utensil_feedback.shifted(solver, continuation, offset)
    else:
        label, clock = "taught_reference", times[first:contact+1]
        if name == "chakin" and getattr(job, "uses_startup_scene", False):
            # Rehearse the full IK fallback without opening the camera or running DP3.
            rule = config.get("chakin_dp3", {})
            source = rule.get("finger_recording", {})
            shot = object_outputs["fixed_chakin"]
            plane = shot.get("quality", {}).get("table_plane")
            if "approach_sha256" in source and plane:
                from . import chasen_live
                center = np.asarray(shot.get("measured_xyz_m", shot["xyz_m"]))
                axes, floor = chasen_live.object_frame(center, plane)
                approach, clock, _, _ = chasen_live.catchreal_reach(
                    catchreal_fingers.approach_recording(source), (center, axes, floor, None),
                    solver, approach, rule["min_ee_height_m"], contact=solver.forward(approach[-1])[hand, :3, 3],
                    motion=motion)
                catchreal_fingers.curl_chakin(source, approach, clock)
                label = "chakin_training_reference"
        motion.segment(label, approach, clock, first_frame=first)
        goal = solver.forward(approach[-1])[hand, :3, 3]
        measured, stamp = wait_for_grasp(job, motion, config, spec, solver, hand, goal, name)
    start = np.asarray(motion.last_receipt["command"])
    if name == "right-cup" and right_grasp:
        from .cup_fingers import close_right_cup
        start = close_right_cup(motion, config, start, right_grasp["fingers"])
        continuation[0, fingers] = right_grasp["fingers"][-1]
    continuation = rejoin_section(continuation, start, config["rejoin_frames"])
    hold_grip = (use_vs and check.get("warning")) or getattr(motion, "hold_grip_ns", None) == stamp
    if hold_grip:
        hold_for_grip(continuation, start, hand, min(spec["recorded_until_frame"], last) - contact)
    elif use_vs:
        # Keep the accepted palm through closure and blend back during the taught lift.
        end = min(spec["recorded_until_frame"], last) - contact
        arm = ARM_INDICES[hand]
        offset = start[arm] - continuation[end, arm]
        continuation[:end+1, arm] = start[arm]
        weights = 1. - smoothstep(np.linspace(0., 1., len(continuation)-end))
        continuation[end+1:, arm] += weights[1:, None] * offset
    if name == "left-cup" and config.get("cup_pick", {}).get("left_thumb_first"):
        play_left_cup_fingers(motion, config, continuation, times, contact, contact,
                              spec["recorded_until_frame"], closing=True)
    elif cloth_frame is not None and not use_vs and (recording := config["chakin_dp3"].get("finger_recording")):
        end = spec["recorded_until_frame"] - contact

        if held_low:
            hold_for_grip(continuation, start, hand, end)

        def cloth_closure(hold):
            return catchreal_fingers.replay(
                job, "chakin", recording, start, continuation, times[contact:last+1], None,
                end, solver=solver, frame=cloth_frame, minimum=pinch_floor, hold_arm=hold)

        try:
            continuation, clock, knots = cloth_closure(hold_grip or held_low)
        except catchreal_fingers.ClothClosureTooLow as exc:
            if hold_grip or held_low or job["mode"] != "live" or getattr(job, "uses_startup_scene", False):
                raise
            # The grasp already passed the approach checks. Discard the low
            # path before sending anything and pinch at the last command.
            motion.check()
            hold_for_grip(continuation, start, hand, end)
            continuation, clock, knots = cloth_closure(True)
            recovery.warn(motion, "F04", f"{exc}。腕を固定した指だけの軌道に切り替えました。")
            write(step_dir(job) / "chakin-held-grip.json", dict(
                reason=str(exc), measured_ns=stamp, minimum_m=pinch_floor, held_through_frame=contact+end))
            motion.check()
        motion.segment("taught_reference", continuation, clock, first_frame=contact, preview_indices=knots)
    else:
        motion.segment("taught_reference", continuation, times[contact:last+1], first_frame=contact)
    return measured, stamp


def recording_path(source, commands, times, first, section, start, blend, *, recording=None):
    last = first + len(section) - 1
    section = rejoin_section(section, start, blend)
    if source is None:
        return section, times[first:last+1], None
    path, stamps, indices = recording if recording is not None else taught.recorded_playback(source, commands, first, last)
    # Lift only the run's joint corrections onto the recorded 50 Hz path.
    delta = section - path[indices]
    for joint in np.flatnonzero(np.any(delta != 0., axis=0)):
        path[:, joint] += np.interp(stamps, stamps[indices], delta[:, joint])
    path[indices] = section
    return path, stamps, indices


def play_recording(motion, source, commands, times, first, section, start, blend, *, direct=None, contact=None):
    path, stamps, indices = recording_path(source, commands, times, first, section, start, blend)
    bowl_grip.carry(motion, path, first, indices)
    if direct and first <= direct["from_frame"] < contact < first + len(section):
        begin, end = indices[[direct["from_frame"] - first, contact - first]]
        clock = stamps[begin:end+1]
        phase = (clock - clock[0]) / (clock[-1] - clock[0])
        arm = ARM_INDICES[1]
        q0, q1 = path[begin, arm], path[end, arm]
        path[begin:end+1, arm] = q0 + smoothstep(phase)[:, None] * (q1 - q0)
        path[end, arm] = q1
        # Keep all simultaneous joints within the shortcut's speed limit.
        travel = np.max(np.abs(np.diff(path[begin:end+1], axis=0)), axis=1)
        intervals = np.maximum(np.diff(phase) * direct["duration_s"], travel / direct["max_speed_rad_s"])
        stamps = stamps.copy()
        stamps[begin+1:end+1] = clock[0] + np.cumsum(intervals)
        stamps[end+1:] += stamps[end] - clock[-1]
    motion.segment("taught_reference", path, stamps, first_frame=first, preview_indices=indices)


def play_bowl_approach(job, config, motion, solver, name, bowl, path, stamps, first, knots, spec, *, yaw_up=0.):
    hand = int(name == "left-cup")
    rule = config.get(name.replace("-", "_") + "_dp3", {})
    if (job["mode"] == "live" and rule.get("mode") == "live"
            and not getattr(job, "uses_startup_scene", False)):
        from .chasen_live import bowl_reach
        if rule.get("table_xy") == "cup_pose":
            source = bowl_grip.recording(rule, bowl, name)
            recorded_grip = catchreal_fingers.finger_commands(source, name)
            path = bowl_grip.open_for_approach(motion, path, hand, recorded_grip,
                                               rule["grip_speed_rad_s"], config["execution"])
        motion.cup_prediction_goal = None
        motion.cup_arrival = None
        motion.cup_stationary = False
        goal, ref = bowl_reach(job, config, motion, solver, name, bowl, path, stamps, first, knots)
        tight_window = motion.cup_stationary or (hand == 1 and ref is not None and rule.get("table_xy") == "cup_pose")
        spec = dict(spec, rolling_arrival=motion.cup_arrival is not None,
                    tracking_tolerance_m=rule["closure_tolerance_m"], stationary_near_goal=tight_window)
    else:
        motion.segment("taught_reference", path, stamps, first_frame=first, preview_indices=knots)
        goal = solver.forward(path[-1])[hand, :3, 3]
        rule = {}
    cup_pose = rule.get("table_xy") == "cup_pose"
    if yaw_up and (not cup_pose or ref is None):
        cup_wrist.raise_for_grasp(motion, yaw_up)
    stable_prediction = cup_pose and getattr(motion, "cup_prediction_goal", None) is not None
    if stable_prediction:
        from .chasen_live import stationary_feedback
        settled = stationary_feedback(config, motion, solver, hand, name, goal)
    else:
        settled = wait_for_grasp(job, motion, config, spec, solver, hand, goal, name)
    if cup_pose or rule.get("grip_sha256"):
        from .chasen_live import BowlClosureObservation, bowl_closure, stationary_feedback
        grip = None
        if spec.get("rolling_arrival"):
            # Reuse only a fresh, successful endpoint prediction. Verify the
            # settled pose again against it before issuing the first finger sample.
            stamp, rotation, points = motion.cup_arrival
            pose = solver.forward(settled[0])[hand]
            distance = np.linalg.norm(goal-pose[:3,3])
            angle = Rotation.from_matrix(rotation @ pose[:3,:3].T).magnitude()
            if 0 <= time.monotonic_ns()-stamp <= config["cameras"]["max_age_ms"]*1e6:
                preview.residual_warning(motion, settled[1], "茶碗の握り込み",
                    ("位置差", distance*1000, rule["closure_tolerance_m"]*1000, "mm"),
                    ("角度差", angle, rule["closure_rotation_rad"], "rad"))
                grip = recorded_grip
                write(step_dir(job)/f"{name}-grip.json",dict(
                    ns=stamp, observations=[dict(ns=stamp,hand_points=points)], grip_rad=grip.tolist(),
                    checkpoint_sha256=rule["sha256"], grip_sha256=source["sha256"], finger_recording=source,
                    arrival_prediction=True, stationary_near_goal=bool(spec.get("stationary_near_goal")),
                    settled_ns=settled[1], position_error_m=float(distance),
                    angle_rad=float(angle)))
        if grip is None and ref is not None:
            def measure_grip(stamp):
                fingers = bowl_closure(job, config, motion, solver, name, bowl, ref, stamp,
                                       previous=motion.cup_prediction_goal if stable_prediction else None)
                if fingers is None and (stable_prediction or spec.get("stationary_near_goal")):
                    raise BowlClosureObservation("B11", "静止後に手の点群を確認できません")
                return fingers

            try:
                grip = measure_grip(settled[1])
            except BowlClosureObservation as exc:
                boundary = recovery.recheck(job, exc.code_id, "指を閉じる前の茶碗と手の位置", exc, motion)
                settled = stationary_feedback(config, motion, solver, hand, name, goal, after=boundary)
                grip = measure_grip(settled[1])
        if grip is None:
            if stable_prediction or spec.get("stationary_near_goal"):
                raise ObservationUnavailable("静止後に手の点群を確認できないため握り込みを停止しました")
            if not cup_pose:
                return "ik_fallback"
            # IK has already settled. Use the same Real closure as the DP3 path.
            grip = recorded_grip
            write(step_dir(job)/f"{name}-recorded-grip.json", dict(finger_recording=source, fallback="ik"))
        bowl_grip.close(motion, hand, grip, rule["grip_speed_rad_s"], source["duration_s"] if cup_pose else None,
                        settings=config["execution"])
        fingers = slice(26, 38) if hand else slice(7, 19)
        motion.bowl_grip = dict(hand=hand, pose=list(motion.last_receipt["command"][fingers]),
                                release=rule["grip_release_frame"], rejoin=rule["grip_rejoin_frame"])


def play_cup_wrist(job, config, motion, source, commands, times, first, section, start, spec, bowl):
    rule = source["right_cup_wrist_yaw"]
    last = first + len(section) - 1
    recording = taught.recorded_playback(source, commands, first, last)
    recorded_yaw = recording[0][:, cup_wrist.YAW].copy()
    blend = config["rejoin_frames"]
    path, stamps, knots = recording_path(source, commands, times, first, section, start, blend, recording=recording)
    if "additional_degrees" in rule:
        solver = TablePinocchioIK(np.eye(4), config["ik"])
        sent_yaw = job["inputs"]["last_motion_receipt"]["command"][cup_wrist.YAW]
        bend = rule
        if "ik_grasp" not in job["args"] and rule.get("grasp_up_degrees"):
            bend = dict(rule, additional_degrees=rule["additional_degrees"]-rule["grasp_up_degrees"])
        cup_wrist.bend_path(path, recorded_yaw, stamps, knots, first, spec, bend, sent_yaw, blend)
        report = dict(reference="recorded_joint", **rule)
    else:
        normal, offset, origin = cup_wrist.table_plane(rule, bowl)
        solver = TablePinocchioIK(np.eye(4), dict(config["ik"], rotation_tolerance_rad=.001))
        path, stamps = cup_wrist.level_path(path, stamps, knots, first, spec, rule, normal, offset, solver)
        report = dict(table_normal=normal.tolist(), plane_offset=offset, table_source=origin,
                      level_by_frame=rule["level_by_frame"], hold_until_frame=rule["hold_until_frame"], rejoin_frame=rule["rejoin_frame"])
    if first == spec["approach_frame"] and (pace := source.get("right_cup_approach_pacing")):
        end = knots[min(last, spec["start_frame"]) - first]
        cup_wrist.smooth_approach(path, stamps, end, pace, solver)
    begin = 0
    fallback = None
    if "ik_grasp" in job["args"]:
        begin = spec["grasp_frame"] - first
        split = knots[begin]
        fallback = play_bowl_approach(job, config, motion, solver, "right-cup", bowl, path[:split+1],
                                      stamps[:split+1], first, knots[:begin+1], spec,
                                      yaw_up=rule.get("grasp_up_degrees", 0.))
    placement = None
    if (last == 330 and first == 0 and isinstance(motion.bowl_grip,dict)
            and config.get("right_cup_dp3",{}).get("table_xy") == "cup_pose"):
        from .kettle_return import fresh_feedback
        sample = next(fresh_feedback(motion,config["execution"]),None)
        if sample is None:
            raise ObservationUnavailable("茶碗を握った直後の右掌姿勢を確認できません")
        placement = cup_wrist.center_held_bowl(path,knots,solver,sample[0],np.asarray(bowl["xyz_m"]))
        placement.update(grasp_ns=sample[1],observed_ns=bowl["monotonic_ns"])
    split = knots[begin]
    tail = path[split:].copy()
    if "ik_grasp" in job["args"]:
        if up := rule.get("grasp_up_degrees"):
            frames = np.interp(stamps[split:], stamps[knots], first + np.arange(len(knots)))
            hold, end = rule["hold_until_frame"], rule["rejoin_frame"]
            tail[:, cup_wrist.YAW] -= np.deg2rad(up)*smoothstep(np.clip((end-frames)/(end-hold), 0., 1.))
        tail = rejoin_section(tail, np.asarray(motion.last_receipt["command"]), blend)
    if fallback == "ik_fallback":
        # Replay the taught closure, then retain its final shape through handoff.
        rule = config["right_cup_dp3"]
        frames, ticks = np.asarray(source["frame_pairs"]).T
        grip_frame = np.interp(source["right_cup_finger_closure"]["grip_sample"], ticks, frames)
        grip_index = knots[int(np.ceil(grip_frame))-first] - split
        motion.bowl_grip = dict(hand=0, pose=tail[grip_index, RIGHT_FINGERS].tolist(),
                                release=rule["grip_release_frame"], rejoin=rule["grip_rejoin_frame"])
        tail[grip_index:, RIGHT_FINGERS] = motion.bowl_grip["pose"]
    else:
        bowl_grip.carry(motion, tail, first+begin, knots[begin:]-split)
    motion.segment("taught_reference", tail, stamps[split:], first_frame=first+begin, preview_indices=knots[begin:]-split)
    if placement is not None:
        # Re-observe after the hand clears the bowl. Never reuse the pickup detection.
        after = motion.last_receipt["sent_ns"]
        try:
            shot = job.ask("observe-grasp-bowl",target="left-cup",after_ns=after,scene_recheck=True)
            if (shot.get("monotonic_ns",0) > after and shot.get("run_id") == job["run_id"]
                    and shot.get("landmark") == "bowl_center" and shot.get("frame") == config["ee_frame"]):
                placement.update(placed_center_m=shot["xyz_m"],placed_ns=shot["monotonic_ns"],
                                 lateral_error_m=shot["xyz_m"][1]-placement["target_y_m"])
        except (TargetNotDetected, ObservationUnavailable) as exc:
            placement["observation_error"] = str(exc)
        write(step_dir(job)/"right-cup-placement.json",placement)
        report["placement"] = placement
    return dict(joint="right_wrist_yaw", **report)


def descending_whisk_path(path, stamps, solver):
    """Remove upward reversals from palm Z, preserving the two endpoint poses."""
    from scipy.interpolate import PchipInterpolator

    poses = np.stack([solver.forward(row)[0] for row in path])
    z = poses[:, 2, 3]
    if z[0] <= z[-1]:
        raise ValueError("茶筅の把持点が接近開始位置より低くありません")
    t = (stamps - stamps[0]) / (stamps[-1] - stamps[0])
    # Bridge local dips from above. Reserve a small, continuous descent
    # through the nearly horizontal portion instead of stopping on a plateau.
    slope = min(.012, .1 * (z[0] - z[-1]))
    envelope = np.minimum(z[0], np.maximum.accumulate((z + slope*t)[::-1])[::-1])
    knots = np.unique(np.r_[np.arange(0, len(path), 5), len(path)-1])
    heights = PchipInterpolator(t[knots], envelope[knots])(t) - slope*t
    result = path.copy()
    for i in range(1, len(path)-1):
        goal = poses[i].copy()
        goal[2, 3] = heights[i]
        result[i, :7] = solver.solve(goal, path[i], path[i], 0, position_tolerance_m=.000001)[0][:7]
    return result


def pace_whisk_approach(path, stamps, solver, speed, contact_speed=None):
    """Shorten near-stationary teaching intervals without changing the grasp path."""
    palm = np.stack([solver.forward(row)[0, :3, 3] for row in path])
    intervals = np.diff(stamps)
    distance = np.linalg.norm(np.diff(palm, axis=0), axis=1)
    joint_travel = np.max(np.abs(np.diff(path, axis=0)), axis=1)
    required = np.maximum(distance / speed, joint_travel / .45)
    scale = np.clip(required / intervals, .25, 1.)
    # Taper the timing change into both neighbors so isolated fast samples
    # don't create abrupt speed changes on entry or exit.
    gradual = scale.copy()
    for k in range(1, min(5, len(scale))):
        weight = .5 + .5*np.cos(np.pi*k/5)
        gradual[k:] = np.maximum(gradual[k:], .25 + weight*(scale[:-k]-.25))
        gradual[:-k] = np.maximum(gradual[:-k], .25 + weight*(scale[k:]-.25))
    near = smoothstep(np.clip((.065 - np.linalg.norm(palm[:-1]-palm[-1], axis=1)) / .02, 0., 1.))
    intervals = intervals * (1. - near * (1. - gradual))
    if contact_speed:
        cap = np.maximum(distance / contact_speed["speed_m_s"], joint_travel / contact_speed["joint_speed_rad_s"])
        intervals += near * np.maximum(0., cap - intervals)
    return np.r_[0., np.cumsum(intervals)]


def wait_chasen_mpa(motion, rule, execution=None):
    """Confirm the measured thumb has stopped before curling the other fingers."""
    from kata.commands import joints_stationary
    from .kettle_return import fresh_feedback, settle_settings
    joint = KAINA_COMMAND_NAMES.index("right_thumb_mpa")
    settings = dict(command_hz=50, feedback_stale_seconds=.3) if execution is None else execution
    settings = dict(settings, settle_seconds=rule["timeout_s"])
    samples = []
    for q, stamp in fresh_feedback(motion, settle_settings(motion, settings)):
        if joints_stationary(samples, stamp, q[[joint]], seconds=rule["stable_s"],
                             spread_rad=np.deg2rad(1), hz=settings["command_hz"]):
            angle = float(np.degrees(q[joint]))
            preview.residual_warning(motion, stamp, "茶筅の右親指MPA",
                                     ("曲げ角の不足", max(0., rule["minimum_deg"] - angle), 0., "°"))
            return angle
    raise ObservationUnavailable("茶筅の右親指MPAの静止を確認できませんでした")


def chasen_mpa_first(motion, path, stamps, indices, contact, grip_end, rule, execution=None):
    joint = KAINA_COMMAND_NAMES.index("right_thumb_mpa")
    end = indices[grip_end-contact]
    # Split at the first ceremony knot on the final MPA plateau.
    plateau = np.flatnonzero(path[:end+1, joint] < path[end, joint] - np.deg2rad(1.))
    split = int(np.searchsorted(indices, plateau[-1]+1 if len(plateau) else 0))
    if not 0 < split < grip_end-contact or path[end, joint] < np.deg2rad(rule["minimum_deg"]):
        raise ValueError("茶筅の親指MPAの教示区間を確認できません")
    cut = indices[split]
    # Move only MPA. Replay the full recording for every other joint once it settles.
    lead = np.repeat(path[:1], cut+1, axis=0)
    lead[:, joint] = path[:cut+1, joint]
    lead[-1, joint] = path[end, joint]
    tail = path.copy()
    tail[:end+1, joint] = lead[-1, joint]
    clock = stamps - stamps[0]
    preview = np.r_[indices[split:grip_end-contact]-cut, indices[grip_end-contact:]]
    # Keep the recorded initial pause. Stretch only the MPA closing stroke.
    rate = rule.get("closing_rate", 1.)
    if not 0 < rate <= 1:
        raise ValueError("親指MPAの閉じ速度倍率が不正です")
    onset = np.flatnonzero(lead[:, joint] > lead[0, joint] + np.deg2rad(1.))
    begin = int(onset[0]) - 1 if onset.size else 0
    lead_clock = clock[:cut+1].copy()
    lead_clock[begin:] = clock[begin] + (lead_clock[begin:] - clock[begin]) / rate
    motion.segment("taught_reference", lead, lead_clock, first_frame=contact,
                   preview_indices=indices[:split+1])
    angle = wait_chasen_mpa(motion, rule, execution)
    motion.segment("taught_reference", tail, clock, first_frame=contact+split, preview_indices=preview)
    return angle


def stagger_chasen_index(path, stamps, indices, end, fraction, lead_in_s=1.):
    """Lead with the taught thumb, then finish both digits on one closure clock."""
    thumb = KAINA_COMMAND_NAMES.index("right_thumb_mpf")
    index = [KAINA_COMMAND_NAMES.index("right_index_" + joint) for joint in ("mp", "pip")]
    clock = stamps[:end+1] - stamps[0]
    bend = path[:end+1, thumb] - path[0, thumb]
    if not 0 < fraction < 1 or bend[-1] <= 1e-6:
        raise ValueError("茶筅の親指MPFの曲げ区間を確認できません")
    progress = bend / bend[-1]
    k = np.flatnonzero(progress >= fraction)[0]
    if not 0 < lead_in_s <= 1.:
        raise ValueError("茶筅の親指の先行時間が不正です")
    thumb_clock = clock - np.minimum(clock, 1.) * (1. - lead_in_s)
    delay = np.interp(fraction, progress[k-1:k+1], thumb_clock[k-1:k+1])
    merged = np.unique(np.r_[clock, thumb_clock[:k], clock + delay])
    grip = np.empty((len(merged), path.shape[1]))
    # Use one normalized curve so neither finger reaches its final angle early.
    closing = merged >= delay
    phase = smoothstep((merged[closing] - delay) / clock[-1])
    for j, name in enumerate(KAINA_COMMAND_NAMES):
        is_thumb = name.startswith("right_thumb_")
        track = thumb_clock if is_thumb else clock
        grip[:,j] = np.interp(merged, track, path[:end+1,j])
        if is_thumb or j in index:
            initial = np.interp(delay, thumb_clock, path[:end+1,j]) if is_thumb else path[0,j]
            if not is_thumb:
                grip[~closing,j] = initial
            grip[closing,j] = initial + phase * (path[end,j] - initial)
    grip[-1] = path[end]
    knots = np.arange(len(path)) if indices is None else np.asarray(indices)
    preview = np.searchsorted(merged, clock[np.minimum(knots, end)])
    after = knots >= end
    preview[after] = len(merged) - 1 + knots[after] - end
    return (np.vstack((grip, path[end+1:])),
            np.r_[stamps[0] + merged, stamps[end+1:] + delay], preview)


def measured_whisk_lift(lift, commands, closed):
    first, last = (pair[0] for pair in lift["frame_pairs"])
    rows, clock, indices = taught.recorded_playback(lift, commands, first, last)
    # The shared first ceremony frame belongs to the old grasp. Use only the
    # new lift for the right arm and decay the actual handoff difference.
    samples = taught.asset({"reference": lift}, "trajectory.npz")["commands"]
    ticks = lift["frame_pairs"][0][1] + clock * lift["fps"]
    arm = taught._interpolate_rows(ticks, np.arange(len(samples)), samples[:, :7])
    rows[:, :7] = arm + (1.-smoothstep(clock/clock[-1]))[:,None]*(closed[:7]-arm[0])
    rows[:, 7:19] = closed[7:19]
    rows[0] = closed
    return rows, clock, indices


def play_measured_grasp(job, config, motion, source, commands, times, palms, first, last, start, *, name=None):
    name = name or job["args"]["measured_grasp"]
    spec = grasp_window(taught.grasp_profile(config, "live"), name, taught.ROOT)
    hand = ("right", "left").index(spec["side"])
    contact = spec["grasp_frame"]
    if "ik_grasp" in job["args"] and (job["args"]["ik_grasp"] != name or not first < contact < last):
        raise ValueError("IK selection and measured grasp disagree")

    rotation = None
    outputs = {}
    tolerance = spec.get("closure_position_tolerance_m")
    whisk = config.get("recorded_grasp", {}) if name == "chasen" else {}
    dp3 = (name in ("chasen","kettle") and job["mode"] == "live" and config.get(name+"_dp3", {}).get("mode") == "live"
           and first == spec["approach_frame"] and last > contact and not getattr(job, "uses_startup_scene", False))
    from . import vs12
    use_vs = (vs12.enabled(job, config, name) and first == spec["approach_frame"] and last > contact)
    reference_shift = np.zeros(3)
    training = dp3 and "training_reference_sha256" in config[name+"_dp3"]
    grasp_lift = whisk.get("approach_lift_m", 0.)
    inward = whisk.get("approach_inward_m", 0.)
    deeper = whisk.get("grasp_forward_m", 0.)
    target_right = whisk.get("side_entry", {}).get("target_right_m", 0.)
    ik = dict(config["ik"], position_tolerance_m=.0001) if grasp_lift else config["ik"]
    if grasp_lift and "position_limit_m" in ik:
        ik["position_limit_m"] = min(ik["position_limit_m"], ik["position_tolerance_m"])
    solver = TablePinocchioIK(np.eye(4), ik)
    wrist_rule = (source or {}).get("right_cup_wrist_yaw") if name == "right-cup" else None
    if first == spec["approach_frame"]:
        if job["mode"] == "recorded" or job["args"].get("reference_only") and "initial_tools" not in job["inputs"]:
            delta = np.zeros(3)
        elif name.endswith("-cup"):
            shot = observe_grasp_bowl(job, config, spec, name, motion)
            xyz = np.asarray(shot["xyz_m"], dtype=float)
            if shot.get("target") != "bowl" or shot.get("landmark") != "bowl_center" or xyz.shape != (3,) or not np.isfinite(xyz).all():
                raise ObservationUnavailable("今回の茶碗中心を確認できませんでした")
            delta = xyz - spec["reference_bowl_xyz_m"]
            outputs["fixed_bowl"] = shot
        else:
            from .utensil_feedback import anchor_for_approach
            after = job["inputs"]["last_motion_receipt"]["sent_ns"]
            if dp3:
                from . import chasen_live
                shot, dp3_frame = chasen_live.initial(job, solver, after, name, config=config, motion=motion)
                if name == "chasen" and not training and not use_vs:
                    # Move both reference paths along table X, keeping the observed cloud fixed.
                    reference_shift = dp3_frame[1][:, 0] * config["chasen_dp3"].get("reference_forward_m", 0.)
            else:
                shot = anchor_for_approach(job, config, name, spec, after)
            delta = taught.object_offset(config, name, spec, shot, job["run_id"])
            delta = delta + reference_shift
            outputs["fixed_" + name] = shot
            if name == "kettle":
                preview.kettle_grasp(job, shot)
    elif first == contact:
        # Keep the pose actually sent by DP while the recorded fingers close.
        if wrist_rule and "additional_degrees" in wrist_rule:
            # Retarget the other joints without feeding the added bend back into arm IK.
            start = start.copy()
            start[cup_wrist.YAW] = commands[first, cup_wrist.YAW]
        sent = solver.forward(start)[hand]
        delta = sent[:3, 3] - palms[first, hand, :3, 3]
        rotation = Rotation.from_matrix(sent[:3, :3] @ palms[first, hand, :3, :3].T)
    else:
        raise ValueError("Measured grasp does not start at an approach or closure handoff")
    blend = config["rejoin_frames"]
    guard_closure = tolerance is not None and first <= contact < last
    end = contact if guard_closure else last
    entry = (source or {}) if name == "right-cup" and first == spec["approach_frame"] else {}
    descent = entry.get("right_cup_descent")
    # Include the landing landmark when an abbreviated preview ends partway through the descent.
    solve_end = max(end, descent["landing_frame"]) if descent else end
    if training:
        path, stamps, reference = chasen_live.training_path(config[name+"_dp3"], dp3_frame, solver, start, hand=hand)
    elif use_vs:
        # IK is solved once against the actual pregrasp in vs12. The old contact
        # and closing-arm commands are never targets for this approach.
        section = commands[first:solve_end+1].copy()
    else:
        approach_solver = None
        if name == "chasen" and first == spec["approach_frame"] and job["mode"] == "live":
            if limits := config.get("chasen_dp3", {}).get("approach_ik"):
                approach_solver = TablePinocchioIK(np.eye(4), dict(ik, **limits))
        section = retarget_grasp_section(commands[first:solve_end+1], palms[first:solve_end+1], first, start, spec, delta,
                                         blend, solver, rotation, approach_lead_m=entry.get("right_cup_approach_lead_m", 0.),
                                         entry_lift_m=whisk.get("entry_lift_m", 0.) if job["mode"] == "live" else 0.,
                                         approach_solver=approach_solver)
    if not training and (grasp_lift or inward) and first == spec["approach_frame"]:
        frames = np.arange(first, solve_end + 1)
        rise = smoothstep(np.clip((frames - first) / blend, 0., 1.))
        fall = smoothstep(np.clip((contact - frames) / (contact - spec["start_frame"]), 0., 1.))
        # After the entry blend, taper the extra height throughout the reach.
        descent_start = min(first + blend, contact - 1)
        remaining = np.clip((contact - frames) / (contact - descent_start), 0., 1.)
        heights = grasp_lift * rise * smoothstep(remaining)
        # Reduce only the outward excursion of the taught right palm.
        outward = np.maximum(0., palms[first, hand, 1, 3] - palms[first:contact+1, hand, 1, 3])
        peak = outward.max()
        lateral = np.zeros_like(heights)
        if inward and peak > 0.:
            n = min(len(outward), len(lateral))
            lateral[:n] = min(inward, peak) * smoothstep(outward[:n] / peak) * fall[:n]
        for i in np.flatnonzero((frames <= contact) & ((heights != 0.) | (lateral != 0.))):
            reference = section[i].copy()
            goal = solver.forward(reference)[hand]
            goal[1, 3] += lateral[i]
            goal[2, 3] += heights[i]
            section[i] = solver.solve(goal, reference, reference, hand, position_tolerance_m=.00001)[0]
    if descent:
        advance_cup_descent(section, commands[first:solve_end+1], spec, delta, descent, solver)
        section = section[:end-first+1]
    direct = (source or {}).get("kettle_direct_approach") if name == "kettle" else None
    closure_check = wrist = None
    if wrist_rule:
        bowl = outputs.get("fixed_bowl") or job["inputs"].get("fixed_bowl")
        wrist = play_cup_wrist(job, config, motion, source, commands, times, first, section, start, spec, bowl)
    elif use_vs and name == "kettle":
        path, stamps, indices = recording_path(source, commands, times, first, section[:contact-first+1], start, blend)
        closure_check, _, _ = vs12.approach(job, config, motion, solver, name, outputs["fixed_kettle"],
                                             path, stamps, first, indices)
        sent = np.asarray(motion.last_receipt["command"])
        carry, clock, knots = recording_path(source, commands, times, contact, section[contact-first:], sent, blend)
        carry[:, ARM_INDICES[hand]] = sent[ARM_INDICES[hand]]
        if closure_check.get("warning") or closure_check.get("qwen_approved"):
            hold_for_grip(carry, sent, hand, len(carry)-1)
        motion.segment("taught_reference", carry, clock, first_frame=contact, preview_indices=knots)
    elif dp3 and name == "kettle":
        from .bowl_placement import confirm_recorded_palm
        if training:
            indices = None
            goal = reference[-1]
            closure = commands[contact:last+1].copy()
        else:
            path, stamps, indices = recording_path(source, commands, times, first, section[:contact-first+1], start, blend)
            # Keep the ceremony approach and clock. Only the DP3 phase follows the demonstration.
            checksum = config["kettle_dp3"].get("guidance_sha256")
            reference = chasen_live.training_poses(checksum, dp3_frame, hand)[1] if checksum else None
            goal = reference[-1] if reference is not None else solver.forward(path[-1])[hand]
            closure = section[contact-first:]
        tolerance = config["kettle_dp3"]["closure_tolerance_m"]
        reason = chasen_live.approach(job,config,motion,solver,outputs["fixed_kettle"],dp3_frame,
                             path,stamps,first,indices,goal[:3,3],tolerance,name="kettle",
                             reference=reference)
        if reason == "ik":
            goal = solver.forward(path[-1])[hand]
        closure_check = confirm_recorded_palm(motion,config,solver,hand,goal,tolerance,
                                               "kettle_grasp_align","やかん把持",max_corrections=0)
        sent = np.asarray(motion.last_receipt["command"])
        carry, clock, knots = recording_path(source, commands, times, contact, closure, sent, blend)
        # Keep the accepted arm posture while the taught fingers close.
        carry[:,19:26] = sent[19:26]
        if training or closure_check.get("warning") or closure_check.get("qwen_approved"):
            from .kettle_return import limited_times
            carry[:,:19] = sent[:19]
            clock = limited_times(carry, clock, config["execution"]["max_speed_rad_s"])
        if recording := config["kettle_dp3"].get("finger_recording"):
            end = spec["recorded_until_frame"] - contact
            carry, clock, knots = catchreal_fingers.replay(
                job, "kettle", recording, sent, carry, clock, knots, end if knots is None else knots[end])
        motion.segment("taught_reference",carry,clock,first_frame=contact,preview_indices=knots)
    elif guard_closure:
        from .bowl_placement import confirm_recorded_palm
        from . import utensil_feedback
        learned_closure = (dp3 and config["chasen_dp3"].get("closure")
                           and contact < whisk["frame_pairs"][-2][0] <= last)
        feedback = not (dp3 or use_vs) and utensil_feedback.enabled(job, config, name)
        if use_vs:
            path, stamps, indices = recording_path(source, commands, times, first, section, start, blend)
            closure_check, _, _ = vs12.approach(job, config, motion, solver, name, outputs["fixed_chasen"],
                                                 path, stamps, first, indices)
        elif dp3:
            if training:
                indices = None
                target = reference[-1,:3,3]
            else:
                path, stamps, indices = recording_path(source, commands, times, first, section, start, blend)
                checksum = config["chasen_dp3"].get("guidance_sha256")
                reference = chasen_live.training_poses(checksum, dp3_frame, hand)[1] if checksum else None
                if reference is not None:
                    reference[:, :3, 3] += reference_shift
                target = (reference[-1,:3,3] if reference is not None else
                          np.asarray(spec["grasp_xyz_m"]) + delta + np.array([deeper, -target_right, 0.]))
            tolerance = config["chasen_dp3"].get("closure_tolerance_m", tolerance)
            reason = chasen_live.approach(job, config, motion, solver, outputs["fixed_chasen"], dp3_frame,
                                          path, stamps, first, indices, target, tolerance, reference=reference)
            if reason == "ik":
                learned_closure = False
        elif feedback:
            path, stamps, indices = recording_path(source, commands, times, first, section, start, blend)
            sample, outputs["fixed_"+name], _ = utensil_feedback.approach(
                job, config, motion, solver, name, spec, outputs["fixed_"+name], path, stamps, first, indices)
        elif first < contact and whisk.get("approach_pacing_m_s"):
            path, stamps, indices = recording_path(source, commands, times, first, section, start, blend)
            if whisk.get("monotone_descent"):
                path = descending_whisk_path(path, stamps, solver)
            if roll := whisk.get("grasp_forearm_roll_deg"):
                from .bowl_placement import _whisk_roll_path
                from .kettle_return import limited_times
                joint = KAINA_COMMAND_NAMES.index("right_forearm")
                target = commands[contact, joint] + np.deg2rad(roll)
                phase = np.linspace(0., 1., 41)
                prep = np.repeat(path[:1], len(phase), axis=0)
                angles = path[0, joint] + smoothstep(phase) * (target - path[0, joint])
                reference = np.vstack((prep, path[1:]))
                angles = np.r_[angles, np.full(len(path)-1, target)]
                offsets = np.zeros((len(reference), 3))
                entry = spec["start_frame"] - first
                begin = entry if indices is None else indices[entry]
                reach_phase = smoothstep((stamps[begin:] - stamps[begin]) / (stamps[-1] - stamps[begin]))
                offsets[len(prep)-1+begin:, 0] = deeper * reach_phase
                low = whisk.get("low_approach")
                if low:
                    knots = np.asarray(low["frames"]) - first
                    lo, peak, hi = knots if indices is None else indices[knots]
                    palm_xy = solver.forward(path[peak])[hand, :2, 3]
                    toward = np.asarray(spec["reference_object_xyz_m"])[:2] + delta[:2] - palm_xy
                    distance = np.linalg.norm(toward)
                    if distance > 0.:
                        weight = smoothstep(np.interp(stamps, stamps[[lo, peak, hi]], [0., 1., 0.]))
                        displacement = toward * min(1., low["toward_whisk_m"] / distance)
                        offsets[len(prep)-1:, :2] += weight[:, None] * displacement
                side = whisk.get("side_entry")
                if side:
                    from scipy.interpolate import PchipInterpolator
                    frames = np.array([side["blend_frame"], side["entry_frame"]]) - first
                    blend_start, horizontal = frames if indices is None else indices[frames]
                    reach_offsets = offsets[len(prep)-1:]
                    palm = np.stack([solver.forward(q)[hand, :3, 3] for q in path])
                    nominal = palm + reach_offsets
                    goal_xyz = nominal[-1].copy()
                    goal_xyz[1] -= target_right
                    clock = stamps[blend_start:]
                    weight = smoothstep(np.clip((clock-clock[0]) /
                                                (stamps[horizontal]-clock[0]), 0., 1.))
                    lateral = PchipInterpolator(
                        stamps[[blend_start, horizontal, -1]],
                        [nominal[blend_start, 1], goal_xyz[1]-side["distance_m"], goal_xyz[1]],
                    )(clock)
                    target_xyz = nominal[blend_start:] + weight[:, None] * (goal_xyz-nominal[blend_start:])
                    target_xyz[:, 1] = nominal[blend_start:, 1] + weight * (lateral-nominal[blend_start:, 1])
                    reach_offsets[blend_start:] = target_xyz - palm[blend_start:]
                rolled = _whisk_roll_path(reference, solver, angles, offsets, keep_yaw=not deeper)
                prep = rolled[:len(phase)]
                path = rolled[len(phase)-1:]
                prep_times = limited_times(prep, phase * 1.5, .45)
                motion.segment("chasen_prepare_forearm", prep, prep_times)
            stamps = pace_whisk_approach(path, stamps, solver, whisk["approach_pacing_m_s"], whisk.get("contact_speed"))
            motion.segment("taught_reference", path, stamps, first_frame=first, preview_indices=indices)
        elif first < contact and (speedup := whisk.get("approach_speedup")):
            path, stamps, indices = recording_path(source, commands, times, first, section, start, blend)
            xyz = np.stack([solver.forward(row)[hand, :3, 3] for row in path])
            dt = np.diff(stamps)
            palm_speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / dt
            joint_speed = np.max(np.abs(np.diff(path, axis=0)), axis=1) / dt
            activity = np.clip(np.maximum(palm_speed / .035, joint_speed / .4), .2, 1.)
            # Smooth timing across isolated low-motion samples without changing poses.
            activity = np.convolve(np.pad(activity, 2, mode="edge"), np.ones(5)/5, mode="valid")
            remaining = np.linalg.norm(xyz[1:] - xyz[-1], axis=1)
            blend_speed = smoothstep(np.clip((remaining - .005) / .020, 0., 1.))
            scale = 1. - blend_speed * (1. - activity / speedup)
            motion.segment("taught_reference", path, np.r_[0., np.cumsum(dt * scale)],
                           first_frame=first, preview_indices=indices)
        elif first < contact:
            play_recording(motion, source, commands, times, first, section, start, blend)
        else:
            motion.last_receipt = job["inputs"]["last_motion_receipt"]
        if not use_vs:
            shift = np.zeros(3)
            if job["mode"] == "live":
                shot = outputs.get("fixed_"+name) or job["inputs"].get("fixed_"+name)
                shift = taught.object_offset(config, name, spec, shot, job["run_id"])
                if not 0 < shot["monotonic_ns"] <= (sample[1] if feedback else motion.last_receipt["sent_ns"]):
                    raise ObservationUnavailable("茶筅の観測が把持前の指令と一致しません")
            goal = palms[contact, hand].copy()
            goal[:3, 3] = np.asarray(spec["grasp_xyz_m"]) + shift
            goal[0, 3] += deeper
            goal[1, 3] -= target_right
            if dp3 and reason == "ik":
                goal = solver.forward(path[-1])[hand]
            elif dp3 and reference is not None:
                goal = reference[-1]
            elif getattr(job, "uses_startup_scene", False) and first == spec["approach_frame"] and job["mode"] == "live":
                # Rehearsal replays the entire raised section without a camera-triggered DP3 cut.
                goal[2, 3] += whisk.get("entry_lift_m", 0.)
            if dp3 and reason == "stable_prediction":
                q, stamp = chasen_live.stationary_feedback(config, motion, solver, hand, name, target)
                closure_check = dict(target_xyz_m=target.tolist(), observed_ns=stamp,
                                     measured_xyz_m=solver.forward(q)[hand,:3,3].tolist(),
                                     position_tolerance_m=tolerance, stationary_handoff=True)
            else:
                closure_check = confirm_recorded_palm(motion, config, solver, hand, goal, tolerance,
                                                      "chasen_grasp_align", "茶筅把持",
                                                      vertical_tolerance=whisk.get("closure_height_tolerance_m"),
                                                      max_corrections=0 if dp3 or feedback or whisk.get("hold_arm_during_closure") else 1,
                                                      contact_speed=whisk.get("contact_speed"))
            if feedback and getattr(motion, "hold_grip_ns", None) == sample[1]:
                closure_check["warning"] = True
            if learned_closure and not closure_check.get("qwen_approved") and config["chasen_dp3"].get("before_close"):
                from .chasen_closure import move_before_close
                closure_check = move_before_close(config, motion, solver, dp3_frame, closure_check)
                shifted_goal = solver.forward(np.asarray(motion.last_receipt["command"]))[hand, :3, 3]
                q, stamp = chasen_live.stationary_feedback(config, motion, solver, hand, name, shifted_goal)
                closure_check.update(observed_ns=stamp, measured_xyz_m=solver.forward(q)[hand,:3,3].tolist())
            # Learned closure constrains the commanded IK path throughout the grip.
            if dp3 and not learned_closure and (minimum := chasen_live.closure_height(config["chasen_dp3"], reason)):
                height = chasen_live.ee_height(closure_check["measured_xyz_m"], dp3_frame)
                warn_grip_height(job, "chasen", height, minimum, closure_check.get("observed_ns"))
        start = np.asarray(motion.last_receipt["command"])
        sent = solver.forward(start)[hand]
        carry = retarget_grasp_section(commands[contact:last+1], palms[contact:last+1], contact, start, spec,
                                       sent[:3, 3]-palms[contact, hand, :3, 3], blend, solver,
                                       Rotation.from_matrix(sent[:3, :3] @ palms[contact, hand, :3, :3].T))
        speed = whisk.get("post_grip_joint_speed_rad_s")
        if speed or whisk.get("post_grip_transition_s"):
            from .kettle_return import limited_times
            path, stamps, indices = recording_path(source, commands, times, contact, carry, start, blend)
            # Only the final measured span (after finger closure) is stretched
            # by the ceremony frame mapping. Restore its clock up to joint speed limits.
            pairs = whisk["frame_pairs"]
            grip_end, measured_start = pairs[-2]
            carry_end, measured_end = pairs[-1]
            end_frame = min(last, grip_end) - contact
            end = end_frame if indices is None else indices[end_frame]
            if whisk.get("hold_arm_during_closure"):
                arm = ARM_INDICES[hand]
                release_delta = start[arm] - path[end, arm]
                path[:end+1, arm] = start[arm]
                if end + 1 < len(path):
                    progress = (stamps[end+1:] - stamps[end]) / (stamps[-1] - stamps[end])
                    path[end+1:, arm] += (1. - smoothstep(progress))[:, None] * release_delta
            if contact <= grip_end < last == carry_end:
                begin = grip_end - contact if indices is None else indices[grip_end - contact]
                clock = stamps[begin:] - stamps[begin]
                duration = whisk.get("post_grip_transition_s", (measured_end - measured_start) / whisk["fps"])
                if whisk.get("post_grip_transition_s"):
                    # Undo repeated source frames before restoring the original sample period.
                    knots = np.rint(np.linspace(0, len(clock)-1, measured_end-measured_start+1)).astype(int)
                    samples = path[begin:][knots].copy()
                    for joint in range(path.shape[1]):
                        path[begin:, joint] = np.interp(clock, clock[knots], samples[:, joint])
                stamps = stamps.copy()
                stamps[begin:] = stamps[begin] + limited_times(path[begin:], clock * (duration / clock[-1]), speed)
            if (not whisk.get("recorded_closure_timing")
                    and (resume_frame := whisk.get("post_grip_resume_frame"))
                    and contact < resume_frame < min(last, grip_end)):
                begin = resume_frame - contact if indices is None else indices[resume_frame - contact]
                xyz = np.stack([solver.forward(row)[hand, :3, 3] for row in path[begin:end+1]])
                intervals = np.diff(stamps[begin:end+1])
                travel = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
                # Compress the near-stationary part between finger closure and lift.
                scale = .35 + .65 * smoothstep(np.clip(travel / (intervals * .025), 0., 1.))
                stamps = np.r_[stamps[:begin+1], stamps[begin] + np.cumsum(intervals * scale),
                               stamps[end+1:] - np.sum(intervals * (1. - scale))]
            if contact_speed := whisk.get("contact_speed"):
                from .bowl_placement import limit_palm_clock
                if end > 0:
                    slow = limit_palm_clock(path[:end+1], stamps[:end+1], solver, hand, **contact_speed)
                    stamps = np.r_[slow, slow[-1] + (stamps[end+1:] - stamps[end])]
            if use_vs:
                # Do not sweep the thumb back across the handle before closing.
                mpa = KAINA_COMMAND_NAMES.index("right_thumb_mpa")
                path[:end+1, mpa] = np.maximum(path[:end+1, mpa], start[mpa])
            if whisk.get("recorded_closure_timing") and contact < grip_end <= last:
                # Restore all 50 Hz samples of the grip without retiming the lift.
                grip, clock, knots = recording_path(whisk, commands, times, contact,
                                                    carry[:end_frame+1], start, blend)
                grip[:, ARM_INDICES[hand]] = start[ARM_INDICES[hand]]
                original = np.arange(len(path)) if indices is None else indices
                indices = np.r_[knots, original[end_frame+1:] - end + len(grip) - 1]
                if (lift := taught.whisk_lift_reference(config)) and last == carry_end:
                    tail, lift_times, lift_indices = measured_whisk_lift(lift, commands, grip[-1])
                    indices = np.r_[knots, lift_indices[1:] + len(grip)-1]
                    path = np.vstack((grip, tail[1:]))
                    stamps = np.r_[clock, clock[-1] + lift_times[1:]]
                else:
                    path = np.vstack((grip, path[end+1:]))
                    stamps = np.r_[clock, clock[-1] + (stamps[end+1:] - stamps[end])]
            elif "index_start_thumb_mpf_fraction" in whisk and contact < grip_end <= last:
                path, stamps, indices = stagger_chasen_index(
                    path, stamps, indices, end, whisk["index_start_thumb_mpf_fraction"],
                    whisk.get("thumb_lead_in_s", 1.))
            if use_vs:
                stamps = limited_times(path[:, ARM_INDICES[hand]], stamps, .8)
            if closure_check.get("warning") or closure_check.get("qwen_approved"):
                hold_for_grip(path, start, hand, int(indices[end_frame]) if indices is not None else end_frame)
            if learned_closure:
                from . import chasen_closure
                chasen_closure.play(job, config, motion, solver, outputs["fixed_chasen"], dp3_frame,
                                    closure_check, contact, grip_end-contact, path, stamps, indices)
            elif (job["mode"] == "live" and not getattr(job, "uses_startup_scene", False)
                    and contact < grip_end <= last and (rule := whisk.get("mpa_before_index"))):
                closure_check["finger_start_mpa_deg"] = chasen_mpa_first(
                    motion, path, stamps, indices, contact, grip_end, rule, config["execution"])
            else:
                motion.segment("taught_reference", path, stamps, first_frame=contact, preview_indices=indices)
        else:
            play_recording(motion, source, commands, times, contact, carry, start, blend)
    elif name == "left-cup" and "ik_grasp" in job["args"] and config.get("left_cup_dp3"):
        path, stamps, knots = recording_path(source, commands, times, first, section[:contact-first+1], start, blend)
        fallback = play_bowl_approach(job, config, motion, solver, name, outputs["fixed_bowl"],
                                      path, stamps, first, knots, spec)
        start = np.asarray(motion.last_receipt["command"])
        play_recording(motion, source, commands, times, contact, section[contact-first:], start, blend)
        if fallback == "ik_fallback":
            # The recording holds the taught grip from frame 980 to this boundary.
            rule = config["left_cup_dp3"]
            motion.bowl_grip = dict(hand=1, pose=list(motion.last_receipt["command"][26:38]),
                                    release=rule["grip_release_frame"], rejoin=rule["grip_rejoin_frame"])
    elif "ik_grasp" in job["args"]:
        play_recording(motion, source, commands, times, first, section[:contact-first+1], start, blend,
                       direct=direct, contact=contact)
        start = np.asarray(motion.last_receipt["command"])
        _, stamp = wait_for_grasp(job, motion, config, spec, solver, hand, solver.forward(start)[hand, :3, 3], name)
        start = np.asarray(motion.last_receipt["command"])
        if getattr(motion, "hold_grip_ns", None) == stamp:
            path, clock, knots = recording_path(source, commands, times, contact, section[contact-first:], start, blend)
            end = min(spec["recorded_until_frame"], last) - contact
            hold_for_grip(path, start, hand, end if knots is None else knots[end])
            motion.segment("taught_reference", path, clock, first_frame=contact, preview_indices=knots)
        else:
            play_recording(motion, source, commands, times, contact, section[contact-first:], start, blend)
    else:
        play_recording(motion, source, commands, times, first, section, start, blend, direct=direct, contact=contact)
    result = boundary_result(job, motion, first, last, "last_motion")
    result["outputs"].update(outputs)
    if wrist is not None:
        result["wrist_yaw"] = wrist
    if closure_check is not None:
        result["grasp_check"] = closure_check
    return result


def section_bounds(args, config, length):
    first, last = args.get("first_frame", 0), args.get("last_frame", length-1)
    bounds = set(args) - {"observe_bowl", "observe_kettle", "observe_utensil", "ik_grasp", "measured_grasp", "reference_only"}
    grasps = {}
    if bounds != {"first_frame", "last_frame"}:
        if not (bounds <= {"after", "until"} or bounds in ({"first_frame", "until"}, {"after", "last_frame"})):
            raise ValueError("A planned reference section requires both frame bounds")
        grasps = grasp_windows(config, taught.ROOT)
        if "after" in args:
            first = grasps[args["after"]]["end_frame"]
        if "until" in args:
            last = grasps[args["until"]]["start_frame"]
    if type(first) != int or type(last) != int or not 0 <= first < last < length:
        raise ValueError("Planned reference section is outside the teaching")
    if any(first < s["end_frame"] and s["start_frame"] < last for s in grasps.values()):
        raise ValueError("A reference section cannot replay a DP interval")
    return first, last


def replay(job, config, stop, *, motion=None, prepared=None, use_taught_bowl=False):
    report, commands, times, palms = prepared if prepared is not None else load(job, config)
    args = job["args"]
    first, last = section_bounds(args, config, len(times))
    start = start_command(job, first)
    if motion is None:
        motion = RemoteMotion.for_skill(job, stop)
    motion.bowl_grip = job["inputs"]["last_motion_receipt"].get("bowl_grip")
    motion.reference_travel_pacing = config.get("reference_travel_pacing")
    motion.smooth_right_cup = (config.get("right_cup_dp3", {}).get("table_xy") == "cup_pose"
                               and (job["args"].get("ik_grasp") == "right-cup"
                                    or (first == 150 and motion.bowl_grip is not None)))
    if "target_mean_palm_speed_m_s" in (motion.reference_travel_pacing or {}):
        motion.travel_kinematics = TablePinocchioIK(np.eye(4), config["ik"])
    live = job.get("mode") == "live"
    source = recorded_section(config, first, last)
    if live and (source or {}).get("kensui_pick") and "initial_tools" in job["inputs"]:
        rule = config["kensui_grasp"]
        if ((first, last) == (rule["first_frame"], rule["carry_frame"])
                or (first, last) == (rule["carry_frame"], rule["last_frame"]) and "fixed_kensui" in job["inputs"]):
            from .kensui_pour import pickup
            return pickup(job, config, source, commands, times, first, last, start, motion)
    pour_rule = (source or {}).get("kensui_pour")
    if pour_rule and (first, last) == (pour_rule["first_frame"], pour_rule["last_frame"]):
        from .kensui_pour import pour
        return pour(job, config, source, commands, times, start, motion)
    carry = (source or {}).get("kettle_carry_height")
    if carry and ((first, last) == (carry["lift_frame"], carry["return_frame"])
                  or ((first, last) == (carry["return_frame"], carry["last_frame"]) and "kettle_carry_height" in job["inputs"])):
        from .kettle_carry import play_carry
        return play_carry(job, config, source, commands, times, first, last, start, motion)
    if config.get("caddy_reference_sha256") and (live or config.get("caddy_arm_reference") or (source or {}).get("caddy_pick")):
        rule = taught.ceremony_caddy_reference(config)
        if (first, last) == (rule["approach_frame"], rule["carry_frame"]):
            pick_source = source if (source or {}).get("caddy_pick") else None
            if pick_source:
                rule = taught.caddy_reference(config)
            return play_caddy(job, config, rule, motion, commands, times, palms, first, last, start, pick_source=pick_source)
        if first == rule["carry_frame"] and "caddy_lift_offset_m" in job["inputs"]:
            return play_caddy(job, config, rule, motion, commands, times, palms, first, last, start)
    whisk = config.get("chasen_placement", {})
    if (whisk.get("motion_edit") and (not live or args.get("reference_only") or source)
            and (first, last) == (whisk["first_frame"], whisk["last_frame"])):
        from .bowl_placement import pace_whisk_withdrawal, limit_whisk_opening_speed, apply_whisk_hold, present_forearm, edited_whisk_approach, edited_whisk_release, edited_whisk_retreat, limited_times
        solver = TablePinocchioIK(np.eye(4), config["ik"])
        begin, release, opened = (whisk[key] for key in ("whisk_observe_frame", "release_frame", "opened_frame"))
        section = rejoin_section(commands[first:last+1], start, config["rejoin_frames"])
        approach = edited_whisk_approach(commands[begin:release+1], solver, whisk["motion_edit"])
        section[begin-first:release-first+1] = approach
        if whisk["motion_edit"].get("present_forearm_back_deg"):
            entry = whisk["bowl_observe_frame"]
            section[entry-first:release-first+1] = present_forearm(
                section[entry-first:release-first+1], begin-entry, solver, whisk["motion_edit"])
        section[release-first:opened-first+1, :7] = approach[-1, :7]
        opening = section[release-first:opened-first+1]
        opening[:] = edited_whisk_release(opening, solver, whisk["motion_edit"])
        section[opened-first:] = edited_whisk_retreat(section[opened-first:], section[opened-first].copy(),
                                                     solver, whisk["motion_edit"], opening[0])
        stamps = limited_times(section, times[first:last+1], .45)
        limit_whisk_opening_speed(stamps, section, release-first, opened-first, whisk["motion_edit"])
        pace_whisk_withdrawal(stamps, section, solver, opened-first, whisk["motion_edit"])
        stamps /= whisk["motion_edit"].get("playback_rate", 1.)
        release_index = release - first
        stamps[release_index:] = stamps[release_index] + (stamps[release_index:] - stamps[release_index]) / whisk["motion_edit"].get("release_speedup", 1.)
        apply_whisk_hold(stamps, opened-first, whisk["motion_edit"])
        motion.segment("chasen_placement", section, stamps, first_frame=first)
        return boundary_result(job, motion, first, last, "last_motion")
    if source or args.get("reference_only") or args.get("measured_grasp"):
        thumb = (source or {}).get("left_cup_thumb_open")
        if live and thumb and first == thumb["open_frame"]:
            from .cup_fingers import wait_for_thumb
            joint = KAINA_COMMAND_NAMES.index(thumb["joint"])
            wait_for_thumb(motion, config["execution"], [joint], np.array([thumb["angle_rad"]]),
                           config["execution"]["home_tolerance_rad"], "左茶碗へ接近する前の親指MPA",
                           after_ns=job["inputs"]["last_motion_receipt"]["sent_ns"])
        cup_entry = first == 0 and source and any(source.get(k) for k in
                    ("right_cup_approach_lead_m", "right_cup_descent", "right_cup_wrist_yaw"))
        cup_handoff = (source or {}).get("right_cup_wrist_yaw") and args.get("measured_grasp") == "right-cup"
        if cup_handoff or cup_entry and (args.get("measured_grasp") == "right-cup" or args.get("reference_only")):
            return play_measured_grasp(job, config, motion, source, commands, times, palms, first, last, start, name="right-cup")
        if args.get("measured_grasp") and (live or "closure_position_tolerance_m" in config["grasps"][args["measured_grasp"]]):
            return play_measured_grasp(job, config, motion, source, commands, times, palms, first, last, start)
        shot = None
        if live and args.get("observe_kettle") == "kettle":
            spec = grasp_window(taught.grasp_profile(config, "live"), "kettle", taught.ROOT)
            shot = taught.observe_tool(job, config, "kettle", job["inputs"]["last_motion_receipt"]["sent_ns"])
            taught.grasp_depth_xyz(config, "kettle", spec, shot, job["run_id"])
            preview.kettle_grasp(job, shot)
        play_recording(motion, source, commands, times, first, commands[first:last+1], start, config["rejoin_frames"])
        result = boundary_result(job, motion, first, last, "last_motion")
        if shot is not None:
            result["outputs"]["fixed_kettle"] = shot
        return result
    kensui = config.get("kensui_grasp") if live else None
    if kensui and ((first, last) == (kensui["first_frame"], kensui["carry_frame"])
                  or ((first, last) == (kensui["carry_frame"], kensui["last_frame"])
                      and job["inputs"].get("fixed_kensui") is not None)):
        return play_kensui_section(job, config, motion, commands, times, palms, first, last, start)
    cloth_place = config.get("chakin_placement") if live or "index_open_frame" in config.get("chakin_placement", {}) else None
    if cloth_place and (first, last) == (cloth_place["first_frame"], cloth_place["last_frame"]):
        from .bowl_placement import place_chakin
        placed = place_chakin(job, config, commands, times, palms, start, motion, use_taught_bowl=use_taught_bowl)
        return dict(boundary_result(job, motion, first, last, "last_motion"), chakin_placement=placed)
    whisk_place = config.get("chasen_placement") if live else None
    if whisk_place and (first, last) == (whisk_place["first_frame"], whisk_place["last_frame"]):
        from .bowl_placement import place_chasen
        placed = place_chasen(job, config, commands, times, palms, start, motion, use_taught_bowl=use_taught_bowl)
        return dict(boundary_result(job, motion, first, last, "last_motion"), chasen_placement=placed)
    placement = config.get("kettle_return")
    use_placement = placement and (not placement.get("replay_reference") or config.get("trajectory_prefix"))
    if use_placement and (first, last) == (placement["first_frame"], placement["last_frame"]):
        from .kettle_return import place_kettle
        section = rejoin_section(commands[first:last+1], start, config["rejoin_frames"])
        placed = place_kettle(job, config, commands, section, motion)
        return dict(boundary_result(job, motion, first, last, "last_motion"), kettle_return=placed)
    initial_shot = cloth_frame = None
    if (live and args.get("ik_grasp") == "chakin" and config.get("chakin_dp3", {}).get("mode") == "live"
            and not getattr(job, "uses_startup_scene", False)):
        from . import chasen_live
        initial_shot, cloth_frame = chasen_live.initial(job, TablePinocchioIK(np.eye(4), config["ik"]),
                                                       job["inputs"]["last_motion_receipt"]["sent_ns"], "chakin", config=config)
        initial_shot = taught.with_recorded_height(config, "chakin", initial_shot,
            grasp_window(taught.grasp_profile(config, "live"), "chakin", taught.ROOT)["reference_object_xyz_m"])
    nominal, object_outputs = object_section(job, config, commands[first:last+1],
        palms[first:last+1] if palms is not None else None, first, last, start, initial_shot=initial_shot)
    section = rejoin_section(nominal, start, config["rejoin_frames"])
    bowl = None
    # An excerpt names the next grasp with "until". The compiled full plan names it explicitly.
    target = args.get("observe_bowl", args.get("until"))
    if target is not None and job.get("mode") == "live":
        spec = taught.grasp_profile(config, "live")["grasps"][target]
        if spec.get("bowl_position_source") == "fixed_depth":
            bowl = observe_bowl(job, config, spec, target)
    if cloth_place and "chakin_lift_offset_m" in object_outputs:
        from .bowl_placement import grip_landmark
        from .kettle_return import fresh_feedback
        motion.last_receipt = job["inputs"]["last_motion_receipt"]
        sample = next(fresh_feedback(motion, config["execution"]), None)
        if sample is None:
            raise ObservationUnavailable("指を閉じる前の右掌の新しい実測を取得できませんでした")
        object_outputs["chakin_in_palm"] = grip_landmark(job, config, job["inputs"]["fixed_chakin"], *sample)
    replay_from = first
    grasp = (report or {}).get("right_cup_grasp")
    left = config.get("cup_pick", {}).get("left_thumb_first") if live else None
    left_grasp = grasp_window(config, "left-cup", taught.ROOT) if left else None
    if live and "ik_grasp" in args:
        sample = play_ik_grasp(job, config, motion, section, times, first, last, grasp, object_outputs, cloth_frame=cloth_frame)
        if cloth_place and args["ik_grasp"] == "chakin":
            from .bowl_placement import grip_landmark
            object_outputs["chakin_in_palm"] = grip_landmark(job, config, object_outputs["fixed_chakin"], *sample)
    elif live and grasp and first <= grasp["frame"] < last:
        from .cup_fingers import RIGHT_FINGERS, close_right_cup
        replay_from = grasp["frame"]
        if first < replay_from:
            motion.segment("taught_reference", section[:replay_from-first+1], times[first:replay_from+1],
                           first_frame=first)
            start = np.asarray(motion.last_receipt["command"])
        closed = close_right_cup(motion, config, start, grasp["fingers"])
        continuation = commands[replay_from:last+1].copy()
        continuation[0, RIGHT_FINGERS] = grasp["fingers"][-1]
        section = rejoin_section(continuation, closed, config["rejoin_frames"])
        motion.segment("taught_reference", section, times[replay_from:last+1], first_frame=replay_from)
    elif left_grasp and first <= left_grasp["grasp_frame"] < last:
        play_left_cup_fingers(motion, config, section, times, first, left_grasp["grasp_frame"],
                              left_grasp["recorded_until_frame"], closing=True)
    elif left and first <= left["release_start_frame"] < last:
        play_left_cup_fingers(motion, config, section, times, first, left["release_start_frame"],
                              left["released_frame"], closing=False)
    else:
        motion.segment("taught_reference", section, times[first:last+1], first_frame=first)
    if use_placement and last == placement["pickup_frame"] and job.get("mode") == "live":
        from .kettle_return import capture_pickup
        shot = object_outputs.get("fixed_kettle", job["inputs"].get("fixed_kettle"))
        object_outputs["kettle_pickup"] = capture_pickup(job, config, motion, shot)
    result = boundary_result(job, motion, first, last, "last_motion")
    result["outputs"].update(object_outputs)
    if bowl is not None:
        result["outputs"]["fixed_bowl"] = bowl
    return result
