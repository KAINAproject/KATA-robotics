"""Align tea utensils to the measured bowl before opening the right hand."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES, KAINA_POLICY_JOINT_NAMES
from policies.reference_replay.pick_place_phases import interpolate_pose
from policies.reference_replay.pinocchio_ik import ARM_INDICES, TablePinocchioIK, retime
from policies.reference_replay.segments import smoothstep

from kata import taught
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.grasp_geometry import GraspConvergence, grasp_window
from kata.modules import read, step_dir, write
from . import preview, recovery, taught_replay
from .cup_fingers import RIGHT_FINGERS
from .kettle_return import fit_finger_release, fresh_feedback, limited_times, live_settle, settle_settings

MAX_PALM_CORRECTION_M = .045


def _in_palm(pose, xyz):
    return pose[:3, :3].T @ (xyz - pose[:3, 3])


def grip_landmark(job, config, shot, measured, stamp):
    """Anchor the last visible cloth landmark to the palm at finger closure."""
    spec = taught.grasp_profile(config, "live")["grasps"]["chakin"]
    xyz = taught.grasp_depth_xyz(config, "chakin", spec, shot, job["run_id"])
    if not 0 < shot["monotonic_ns"] < stamp:
        raise ObservationUnavailable("茶巾の深度と指を閉じる位置の実測時刻が一致しません")
    pose = TablePinocchioIK(np.eye(4), config["ik"]).forward(measured)[0]
    return dict(run_id=job["run_id"], frame=config["ee_frame"], observed_ns=stamp,
                xyz_m=_in_palm(pose, xyz).tolist())


def _held_cloth(job, config, palms):
    sample = job["inputs"].get("chakin_in_palm")
    if sample is not None:
        xyz = np.asarray(sample["xyz_m"], dtype=float)
        if (sample["run_id"] != job["run_id"] or sample["frame"] != config["ee_frame"]
                or not 0 < sample["observed_ns"] <= job["inputs"]["last_motion_receipt"]["sent_ns"]
                or xyz.shape != (3,) or not np.isfinite(xyz).all()):
            raise ObservationUnavailable("今回掴んだ茶巾の掌に対する位置がありません")
        return xyz, "grasp"
    # The selected placement can start with a cloth already in the hand.
    spec = grasp_window(taught.grasp_profile(config, "live"), "chakin")
    xyz = np.asarray(spec["reference_object_xyz_m"])
    if "measured_grasp_orientation_xyzw" in spec:
        rotation = Rotation.from_quat(spec["measured_grasp_orientation_xyzw"])
        return rotation.inv().apply(xyz - spec["grasp_xyz_m"]), "teaching"
    return _in_palm(palms[spec["grasp_frame"], 0], xyz), "teaching"


def _bowl_center(shot):
    center = np.asarray(shot.get("xyz_m"), dtype=float)
    if (shot.get("target") != "bowl" or shot.get("landmark") != "bowl_center" or shot.get("camera") != "d435"
            or center.shape != (3,) or not np.isfinite(center).all()):
        raise ObservationUnavailable("茶碗の中心をD435で確認できませんでした")
    return center


def _bowl_opening(shot):
    center = _bowl_center(shot)
    bounds = np.asarray(shot.get("quality", {}).get("handover_cup", {}).get("bounds"), dtype=float)
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[0] >= bounds[1]) or np.any(center < bounds[0]) or np.any(center > bounds[1])):
        raise ObservationUnavailable("茶碗の開口をD435で確認できませんでした")
    return center, bounds[1, 2], float(.5 * min(bounds[1, :2] - bounds[0, :2]))


def _chakin_release_feedback(motion, config, solver, target, bowl_opening, cloth):
    rule = config["chakin_placement"]
    control = config["grasp_control"]
    hz = config["execution"]["command_hz"]
    aligned = GraspConvergence(dict(control, settled_radius_m=rule["ee_position_tolerance_m"]), target[:3, 3], hz)
    latest = None
    actual = None
    samples = fresh_feedback(motion, settle_settings(motion, config["execution"]))
    for measured, stamp in samples:
        actual = solver.forward(measured)[0]
        xyz = actual[:3, 3]
        angle = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).magnitude()
        check = aligned.update(stamp, xyz, rotation=actual[:3, :3])
        preview.convergence(motion, stamp, check["distance_m"], aligned.radius, final=check["converged"])
        cloth_xyz = xyz + actual[:3, :3] @ cloth
        latest = dict(ee_xyz_m=xyz.tolist(), ee_from_bowl_m=(xyz - bowl_opening).tolist(),
                      ee_position_error_m=check["distance_m"], ee_rotation_error_rad=float(angle),
                      stable=check["converged"], ready=check["converged"],
                      dwell_ns=check["dwell_ns"], observed_ns=stamp, estimated_cloth_xyz_m=cloth_xyz.tolist(),
                      horizontal_error_m=float(np.linalg.norm(cloth_xyz[:2] - bowl_opening[:2])),
                      clearance_m=float(cloth_xyz[2] - bowl_opening[2]))
        if latest["ready"]:
            break
    if latest and latest["stable"]:
        latest["warning"] = release_warning(motion, latest, rule, "茶巾")
    return latest, actual


def release_warning(motion, sample, rule, label):
    return preview.residual_warning(motion, sample["observed_ns"], label + "の放し位置",
        ("位置差", sample["ee_position_error_m"]*1000, rule["ee_position_tolerance_m"]*1000, "mm"),
        ("姿勢差", sample["ee_rotation_error_rad"], rule["ee_rotation_tolerance_rad"], "rad"))


def _can_correct_ee(feedback, rule):
    return (feedback is not None and not feedback["ready"] and feedback["stable"]
            and feedback["ee_position_error_m"] <= rule["max_ee_correction_m"]
            and feedback["ee_rotation_error_rad"] <= rule["max_ee_correction_rad"])


def _corrected_palm(solver, start, target, actual, hand=0):
    goal = solver.forward(start)[hand]
    shift = target[:3, 3] - actual[:3, 3]
    turn = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T)
    goal[:3, 3] += shift
    goal[:3, :3] = turn.as_matrix() @ goal[:3, :3]
    return goal, dict(translation_m=shift.tolist(), rotation_rad=float(turn.magnitude()))


def limit_palm_clock(rows, times, solver, hand, speed_m_s, joint_speed_rad_s):
    xyz = np.stack([solver.forward(row)[hand, :3, 3] for row in rows])
    translation = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    joint_travel = np.max(np.abs(np.diff(rows, axis=0)), axis=1)
    intervals = np.maximum(np.diff(times), np.maximum(translation / speed_m_s, joint_travel / joint_speed_rad_s))
    return np.r_[times[0], times[0] + np.cumsum(intervals)]


def confirm_recorded_palm(motion, config, solver, hand, target, tolerance, phase, label, **options):
    return _confirm_recorded_palm(motion, config, solver, hand, target, tolerance, phase, label, **options)


def _confirm_recorded_palm(motion, config, solver, hand, target, tolerance, phase, label, *,
                          angle_tolerance=None, vertical_tolerance=None, on_check=None,
                          palm_offset=None, finger_goals=None, index_midpoint=False,
                          max_corrections=1, prior_translation_m=0., max_correction_m=MAX_PALM_CORRECTION_M,
                          hold_joint=None, contact_speed=None):
    """Confirm stillness at the measured landmark. Report each residual independently."""
    hz = config["execution"]["command_hz"]
    control = config["grasp_control"]
    if phase == "chasen_grasp_align" and live_settle(motion, config["execution"]):
        control = {**control, **config.get("chasen_dp3", {}).get("stationary_closure", {})}
    gate = GraspConvergence(dict(control, settled_radius_m=tolerance), target[:3, 3], hz)
    # Opposite finger movements can leave their centroid unchanged.
    tips_gates = [GraspConvergence(control, None, hz) for _ in finger_goals] if finger_goals is not None else []
    for measured, stamp in fresh_feedback(motion, settle_settings(motion, config["execution"])):
        actual = solver.forward(measured)[hand]
        xyz = actual[:3, 3] if palm_offset is None else actual[:3, 3] + actual[:3, :3] @ palm_offset
        angle = float(Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).magnitude())
        if finger_goals is not None:
            tips = solver.right_index_ee_midpoint(measured)[None, :] if index_midpoint else solver.right_fingertips(measured)
            xyz = tips.mean(axis=0)
            errors = np.linalg.norm(tips - finger_goals, axis=1)
        check = gate.update(stamp, xyz, rotation=actual[:3, :3])
        if finger_goals is not None:
            checks = [g.update(stamp, point) for g, point in zip(tips_gates, tips, strict=True)]
            check["converged"] = check["converged"] and all(c["converged"] for c in checks)
            check["dwell_ns"] = min(check["dwell_ns"], *(c["dwell_ns"] for c in checks))
        error = check["distance_m"]
        metric = "収束誤差"
        if vertical_tolerance is not None:
            delta = xyz - target[:3, 3]
            horizontal, vertical = float(np.linalg.norm(delta[:2])), float(abs(delta[2]))
            error, metric = horizontal, "水平誤差"
        if finger_goals is not None:
            error, metric = float(errors.max()), "指先最大誤差"
        preview.convergence(motion, stamp, error, tolerance, final=check["converged"], metric=metric)
        if check["converged"]:
            break
    else:
        raise ObservationUnavailable(f"{label}の直前に新しい手先実測で静止を確認できませんでした")
    motion.check()
    row = dict(target_xyz_m=target[:3, 3].tolist(), measured_xyz_m=xyz.tolist(), observed_ns=stamp,
               position_error_m=check["distance_m"], position_tolerance_m=tolerance, rotation_error_rad=angle,
               dwell_ns=check["dwell_ns"], converged=True, stationary=True, corrected=False, corrections=0)
    residuals = [(metric, error*1000, tolerance*1000, "mm"), ("姿勢差", angle, angle_tolerance, "rad")]
    if vertical_tolerance is not None:
        row.update(horizontal_error_m=horizontal, horizontal_tolerance_m=tolerance,
                   vertical_error_m=vertical, vertical_tolerance_m=vertical_tolerance)
        residuals.append(("高さの差", vertical*1000, vertical_tolerance*1000, "mm"))
    if index_midpoint:
        row["tracking_point"] = "index_ee_midpoint"
    elif finger_goals is not None:
        row.update(fingertips_xyz_m=tips.tolist(), target_fingertips_xyz_m=finger_goals.tolist(),
                   fingertip_errors_m=errors.tolist())
    row["warning"] = preview.residual_warning(motion, stamp, label, *residuals)
    if on_check:
        on_check([row])
    return row


def ordered_chakin_release(motion, config, commands, times):
    rule = config["chakin_placement"]
    release, split, opened = (rule[k] for k in ("release_frame", "index_open_frame", "released_frame"))
    if not release < split < opened:
        raise ValueError("茶巾を放す指の教示区間が無効です")
    index = [KAINA_COMMAND_NAMES.index("right_index_" + joint) for joint in ("mp", "pip")]
    start = np.asarray(motion.last_receipt["command"])
    target = commands[opened, index]
    rows = np.tile(start, (split-release+1, 1))
    rows[:, index] += smoothstep(np.linspace(0., 1., len(rows)))[:, None] * (target-start[index])
    motion.segment("chakin_index_open", rows, times[release:split+1], first_frame=release)
    from .cup_fingers import wait_for_fingers
    measured, stamp = wait_for_fingers(motion, config["execution"], index, target, rule["index_tolerance_rad"],
                                        "茶巾を放す右人差し指")

    start = np.asarray(motion.last_receipt["command"])
    # Both arms hold the release pose. The open index stays put as the remaining fingers release.
    rows = np.tile(start, (opened-split+1, 1))
    rows[:, RIGHT_FINGERS] += (smoothstep(np.linspace(0., 1., len(rows)))[:, None]
                               * (commands[opened, RIGHT_FINGERS]-start[RIGHT_FINGERS]))
    rows[:, index] = start[index]
    motion.segment("chakin_thumb_open", rows, times[split:opened+1], first_frame=split)
    return dict(index_target_rad=target.tolist(), index_measured_rad=measured[index].tolist(), index_observed_ns=stamp)


def place_chakin(job, config, commands, times, palms, start, motion, *, use_taught_bowl=False):
    rule = config["chakin_placement"]
    first, last = rule["first_frame"], rule["last_frame"]
    observe, release, opened = rule["observe_frame"], rule["release_frame"], rule["released_frame"]
    drop = rule["reference_release"]["frame"]
    if not 0 <= first < observe < release <= drop < opened < last < len(commands):
        raise ValueError("茶巾を置く教示区間が無効です")
    cloth, origin = _held_cloth(job, config, palms)
    fingers = start[RIGHT_FINGERS]
    leading = taught_replay.rejoin_section(commands[first:observe+1], start,
                                           rule.get("carry_rejoin_frames", config["rejoin_frames"]))
    leading[:, RIGHT_FINGERS] = fingers
    motion.segment("chakin_carry", leading, times[first:observe+1], first_frame=first)
    receipt = motion.last_receipt
    if job["mode"] == "live" and not use_taught_bowl:
        def read_opening(cutoff):
            spec = taught.grasp_profile(config, "live")["grasps"]["left-cup"]
            shot = taught_replay.observe_bowl(job, config, spec, "left-cup", after_ns=max(receipt["sent_ns"], cutoff))
            return shot, _bowl_opening(shot)

        bowl, (center, rim, radius) = recovery.read_again(job, "F06", "茶巾を置く茶碗の開口", read_opening, motion=motion)
        bowl_opening = np.r_[center[:2], rim]
    else:
        bowl_opening = np.asarray(rule["reference_bowl_opening_xyz_m"])
        bowl = dict(source="teaching", opening_xyz_m=bowl_opening.tolist())
        rim, radius = float(bowl_opening[2]), None
    bowl_shift = bowl_opening - rule["reference_bowl_opening_xyz_m"]
    preview.position_warning(motion, bowl, "所作10の茶碗", bowl_shift, rule["max_shift_m"])
    # Translate the taught command pose with the bowl. IK and the feedback
    # gate share this endpoint in the same kinematic model.
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    target = palms[drop, 0].copy()
    target[:3, 3] += bowl_shift
    sent_release = palms[release, 0]
    shift = target[:3, 3] - sent_release[:3, 3]
    turn = Rotation.from_matrix(target[:3, :3] @ sent_release[:3, :3].T)
    reference = dict(frame=drop, source="taught_command_fk",
                     ee_from_bowl_m=(target[:3, 3] - bowl_opening).tolist(),
                     ee_quaternion_xyzw=Rotation.from_matrix(target[:3, :3]).as_quat().tolist())
    start = np.asarray(receipt["command"])
    approach = commands[observe:release+1].copy()
    approach[:, RIGHT_FINGERS] = fingers
    placement = dict(side="right", approach_frame=observe, start_frame=release, recorded_until_frame=release)
    approach = taught_replay.retarget_grasp_section(approach, palms[observe:release+1], observe, start,
                                                    placement, shift, release-observe, solver, rotation=turn)
    approach = taught_replay.rejoin_section(approach, start, config["rejoin_frames"])
    motion.segment("chakin_above_bowl", approach, times[observe:release+1], first_frame=observe)

    feedback, actual = _chakin_release_feedback(motion, config, solver, target, bowl_opening, cloth)
    report = dict(bowl=bowl, cloth_in_palm_m=cloth.tolist(), cloth_position_source=origin, applied_shift_m=shift.tolist(),
                  rim_z_m=rim, opening_radius_m=radius, bowl_shift_m=bowl_shift.tolist(), reference_release=reference,
                  target_ee_xyz_m=target[:3, 3].tolist(), ee_position_tolerance_m=rule["ee_position_tolerance_m"],
                  ee_rotation_tolerance_rad=rule["ee_rotation_tolerance_rad"], release_check=feedback)
    path = step_dir(job) / "chakin-placement.json"
    write(path, report)
    if not feedback or not feedback["stable"]:
        raise ObservationUnavailable("茶巾を離す前に右掌の静止を確認できませんでした")

    # The tracked cloth point is offset from its footprint, even at the
    # taught pose. Its distance to the bowl center is diagnostic only.
    if "index_open_frame" in rule:
        report["finger_release"] = ordered_chakin_release(motion, config, commands, times)
        write(path, report)
    else:
        start = np.asarray(motion.last_receipt["command"])
        opening = np.tile(start, (opened-release+1, 1))
        opening[:, RIGHT_FINGERS] = commands[release:opened+1, RIGHT_FINGERS]
        opening = taught_replay.rejoin_section(opening, start, config["rejoin_frames"])
        motion.segment("chakin_release_in_bowl", opening, times[release:opened+1], first_frame=release)
    retreat = taught_replay.rejoin_section(commands[opened:last+1], np.asarray(motion.last_receipt["command"]),
                                           config["rejoin_frames"])
    motion.segment("chakin_retreat", retreat, times[opened:last+1], first_frame=opened)
    return report


@dataclass(frozen=True)
class HeldWhisk:
    offset: np.ndarray
    axis: np.ndarray
    bristle_tip: np.ndarray
    length: float
    radius: float
    release_axis: np.ndarray | None = None

    @classmethod
    def from_teaching(cls, relative_palm, bowl, observation, rule, release_axis):
        palm = relative_palm.copy()
        palm[:3, 3] += bowl
        return cls(_in_palm(palm, observation["center_xyz_m"]), palm[:3, :3].T @ observation["axis_xyz"],
                   _in_palm(palm, observation["bristle_tip_xyz_m"]), rule["length_m"], rule["bristle_radius_m"],
                   release_axis)

    def toward(self, other, fraction):
        # Interpolate the two synchronized RGB-D measurements in the moving palm's frame.
        axis = (1. - fraction) * self.axis + fraction * other.axis
        return HeldWhisk((1. - fraction) * self.offset + fraction * other.offset, axis / np.linalg.norm(axis),
                         (1. - fraction) * self.bristle_tip + fraction * other.bristle_tip,
                         self.length, self.radius, self.release_axis)

    def geometry(self, palm, bowl_opening, opening):
        xyz = palm[:3, 3] + palm[:3, :3] @ self.offset
        tip = palm[:3, 3] + palm[:3, :3] @ self.bristle_tip
        axis = palm[:3, :3] @ self.axis
        handle_z = tip[2] - self.length * axis[2]
        vertical_radius = self.radius * np.sqrt(max(0., 1. - axis[2]**2))
        clearance = min(handle_z, tip[2]) - vertical_radius - bowl_opening[2]
        delta = tip[:2] - bowl_opening[:2]
        distance = np.linalg.norm(delta)
        # Bound the furthest edge of the tilted bristle disk. For any radial
        # vector u on the disk, u is perpendicular to the axis and |u| <= radius.
        projected = np.sqrt(max(0., distance**2 - (delta @ axis[:2])**2))
        outer = np.sqrt(distance**2 + 2 * self.radius * projected + self.radius**2)
        axis_error = (float(np.arccos(np.clip(axis @ self.release_axis, -1., 1.)))
                      if self.release_axis is not None else None)
        return dict(estimated_whisk_xyz_m=xyz.tolist(), axis_xyz=axis.tolist(), bristle_tip_xyz_m=tip.tolist(),
                    horizontal_error_m=float(distance), footprint_radius_m=float(outer - distance),
                    opening_margin_m=float(opening - outer), clearance_m=float(clearance),
                    bristles_down=bool(axis[2] <= 0.), bristle_axis_error_rad=axis_error)


def _settled_whisk_palm(config, motion, solver):
    execution = config["execution"]
    gate = GraspConvergence(config["grasp_control"], None, execution["command_hz"])
    for joints, stamp in fresh_feedback(motion, settle_settings(motion, execution)):
        palm = solver.forward(joints)[0]
        if gate.update(stamp, palm[:3, 3], rotation=palm[:3, :3])["converged"]:
            return palm, stamp
    raise ObservationUnavailable("茶筅を置く前に右掌が安定しませんでした")


def _observe_whisk(job, config, motion, solver, bowl, landmarks=None):
    execution = config["execution"]
    before, before_ns = _settled_whisk_palm(config, motion, solver)
    shot = job.ask("observe-grasp-utensil", target="chasen", held_near_xyz_m=before[:3, 3].tolist())
    stamp = shot.get("monotonic_ns", 0)
    xyz = np.asarray(shot.get("xyz_m"), dtype=float)
    quality = shot.get("quality", {})
    axis = np.asarray(quality.get("axis_xyz"), dtype=float)
    tip = np.asarray(quality.get("bristle_tip_xyz_m"), dtype=float)
    visible_length = quality.get("visible_length_m", 0.)
    if (shot.get("target") != "chasen" or shot.get("landmark") != "whisk_body" or shot.get("source") != "held_rgbd"
            or shot.get("run_id") != job["run_id"] or shot.get("frame") != config["ee_frame"]
            or shot.get("side") != "right" or shot.get("camera") != "d435"
            or not before_ns < stamp or not shot.get("session_id") or shot["session_id"] != bowl.get("session_id")
            or xyz.shape != (3,) or axis.shape != (3,) or not np.isfinite([xyz, axis]).all()
            or not .98 < np.linalg.norm(axis) < 1.02 or np.linalg.norm(xyz-before[:3, 3]) >= .18):
        raise ObservationUnavailable("茶碗を測った同じD435で、右手の茶筅の位置と向きを確認できませんでした")
    if (tip.shape != (3,) or not isinstance(visible_length, (int, float)) or not .065 <= visible_length <= .14
            or not np.allclose(tip - xyz, .5 * visible_length * axis, rtol=0., atol=1e-5)):
        raise ObservationUnavailable("保持中の茶筅の穂先をD435で確認できませんでした")
    sample = next((joints for joints, when in fresh_feedback(motion, execution) if when > stamp), None)
    if sample is None:
        raise ObservationUnavailable("茶筅を測った後の右掌の実測を取得できませんでした")
    palm = solver.forward(sample)[0]
    turn = Rotation.from_matrix(palm[:3, :3] @ before[:3, :3].T).magnitude()
    if np.linalg.norm(palm[:3, 3] - before[:3, 3]) > .006 or turn > .07:
        raise ObservationUnavailable("D435で茶筅を測っている間に右掌が動きました")

    if landmarks is not None:
        rule = config["chasen_placement"]
        radius, length = rule["bristle_radius_m"], rule["length_m"]
        axis_ref = landmarks["release"].get("axis_xyz")
        release_axis = np.asarray(axis_ref) if axis_ref is not None else None
    else:
        dx, dy, length = read(Path("/kata/library/operator-tools/catalog.json"))["tea_whisk"]["size_m"]
        radius, release_axis = max(dx, dy) / 2, None
    return HeldWhisk(_in_palm(palm, xyz), palm[:3, :3].T @ (axis / np.linalg.norm(axis)),
                     _in_palm(palm, tip), max(length, visible_length), radius, release_axis), shot, palm


def _measured_whisk_path(config, commands, solver, landmarks=None):
    """Measured palm poses relative to the unobstructed teaching bowl, in robot axes."""
    rule = config["chasen_placement"]
    first, last = rule["whisk_observe_frame"], rule["release_frame"]
    if source := rule.get("reference"):
        if landmarks is None:
            landmarks = taught.whisk_placement_landmarks(config)
        rows = taught.measured_commands(source, np.arange(first, last+1))
        poses = np.stack([solver.forward(row)[0] for row in rows])
        poses[:, :3, 3] -= landmarks["bowl"]["xyz_m"]
        return poses
    path = Path("/kata/library/references/sadocomplete-chasen-placement.json")
    if checksum := rule.get("measured_path_sha256"):
        taught.checked(path, checksum)
    source = read(path)
    ref = config["reference"]
    arm = ARM_INDICES[0]
    measured = np.asarray(source["right_arm_rad"], dtype=float)
    if (any(source[k] != ref[k] for k in ("session", "episode", "fps", "recording_manifest_sha256"))
            or source["ee_frame"] != config["ee_frame"] or source["bowl_observe_frame"] != rule["bowl_observe_frame"]
            or (source["first_frame"], source["last_frame"]) != (first, last)
            or not np.allclose(source["bowl_opening_xyz_m"], rule["reference_bowl_opening_xyz_m"], atol=1e-8, rtol=0)
            or source["joint_names"] != [KAINA_POLICY_JOINT_NAMES[i] for i in arm]
            or measured.shape != (last-first+1, len(arm)) or not np.isfinite(measured).all()):
        raise ValueError("茶筅を放す教示の関節実測と再生区間が一致しません")
    rows = commands[first:last+1].copy()
    rows[:, arm] = measured
    poses = np.stack([solver.forward(row)[0] for row in rows])
    poses[:, :3, 3] -= source["bowl_opening_xyz_m"]
    return poses


def _check_whisk_clearance(pose, whisk, bowl_opening, opening, rule):
    geometry = whisk.geometry(pose, bowl_opening, opening)
    if geometry["clearance_m"] < rule["minimum_rim_clearance_m"]:
        raise GraspNotConverged("茶筅と茶碗の縁のすき間を確保できませんでした")
    if pose[2, 3] - bowl_opening[2] < rule["palm_rim_clearance_m"]:
        raise GraspNotConverged("右掌と茶碗の縁のすき間を確保できませんでした")


def _bristles_fit(geometry, rule):
    angle = geometry["bristle_axis_error_rad"]
    orientation_ok = geometry["bristles_down"] if angle is None else angle <= rule["bristle_axis_tolerance_rad"]
    return geometry["opening_margin_m"] >= 0. and orientation_ok


def _ee_at_release(feedback, rule):
    return (feedback["ee_position_error_m"] <= rule["ee_position_tolerance_m"]
            and feedback["ee_rotation_error_rad"] <= rule["ee_rotation_tolerance_rad"])


def _whisk_release_feedback(motion, config, solver, target, whisk, bowl_opening, opening, *, after_ns=0):
    rule = config["chasen_placement"]
    control = config["grasp_control"]
    hz = config["execution"]["command_hz"]
    aligned = GraspConvergence(dict(control, settled_radius_m=rule["ee_position_tolerance_m"]), target[:3, 3], hz)
    latest = None
    palm = None
    samples = fresh_feedback(motion, settle_settings(motion, config["execution"]))
    for joints, stamp in samples:
        if stamp <= after_ns:
            continue
        palm = solver.forward(joints)[0]
        geometry = whisk.geometry(palm, bowl_opening, opening) if whisk is not None else {}
        angle = Rotation.from_matrix(target[:3, :3] @ palm[:3, :3].T).magnitude()
        safe = whisk is None or (_bristles_fit(geometry, rule)
            and geometry["clearance_m"] >= rule["minimum_rim_clearance_m"]
            and palm[2, 3] - bowl_opening[2] >= rule["palm_rim_clearance_m"])
        ee_xyz = palm[:3, 3]
        check = aligned.update(stamp, ee_xyz, rotation=palm[:3, :3])
        preview.convergence(motion, stamp, check["distance_m"], aligned.radius, final=check["converged"])
        latest = dict(**geometry, observed_ns=stamp,
                      ee_from_bowl_m=(ee_xyz - bowl_opening).tolist(), ee_position_error_m=check["distance_m"],
                      ee_quaternion_xyzw=Rotation.from_matrix(palm[:3, :3]).as_quat().tolist(),
                      ee_rotation_error_rad=float(angle), dwell_ns=check["dwell_ns"],
                      ready=check["converged"] and bool(safe), stable=check["converged"])
        if latest["stable"]:
            latest["warning"] = release_warning(motion, latest, rule, "茶筅")
            break
    return latest, palm


def _align_whisk(motion, config, solver, goal, whisk, bowl_opening, opening, actual, report, path):
    rule = config["chasen_placement"]
    # The plastic bristles can be within a millimeter of the taught opening margin.
    solve_tolerance = .0003 if "reference_bowl_center" in rule else None
    remaining_m = rule["max_ee_correction_m"]
    remaining_rad = rule["max_ee_correction_rad"]
    feedback = report["release_check"]
    for _ in range(2):
        if not _can_correct_ee(feedback, rule):
            break
        distance, angle = feedback["ee_position_error_m"], feedback["ee_rotation_error_rad"]
        if whisk is not None and _ee_at_release(feedback, rule):
            # Only correct towards the teaching. An incompatible grip cannot be
            # made releasable by moving the palm away from the recorded pose.
            if not _bristles_fit(whisk.geometry(goal, bowl_opening, opening), rule):
                break
        if distance > remaining_m or angle > remaining_rad:
            break
        remaining_m -= distance
        remaining_rad -= angle
        previous = actual
        start = np.asarray(motion.last_receipt["command"])
        blend = smoothstep(np.linspace(0., 1., 11))
        if whisk is not None:
            for pose in interpolate_pose(actual, goal, blend):
                _check_whisk_clearance(pose, whisk, bowl_opening, opening, rule)
        command_goal, correction = _corrected_palm(solver, start, goal, actual)
        command_path = interpolate_pose(solver.forward(start)[0], command_goal, blend)
        arm = ARM_INDICES[0]
        rows = np.tile(start, (len(blend), 1))
        for i, pose in enumerate(command_path[1:], start=1):
            rows[i, arm] = solver.solve(pose, start, rows[i - 1], 0, position_tolerance_m=solve_tolerance)[0][arm]
        motion.segment("chasen_ee_align", rows, retime(rows, fps=config["reference"]["fps"], rate=1., speed=.45))
        report.setdefault("before_ee_correction", feedback)
        report.setdefault("ee_correction", correction)
        feedback, actual = _whisk_release_feedback(motion, config, solver, goal, whisk, bowl_opening, opening)
        report.setdefault("ee_corrections", []).append(dict(correction, release_check=feedback))
        report["release_check"] = feedback
        write(path, report)
        if actual is None or feedback["ready"]:
            break
        # Require a measured response along the requested motion before correcting again.
        requested = solver.error(previous, goal)
        response = solver.error(previous, actual)
        if response @ requested <= config["ik"]["position_tolerance_m"] * np.linalg.norm(requested):
            break
    return feedback


def edited_whisk_approach(rows, solver, edit):
    joint = KAINA_COMMAND_NAMES.index("right_forearm")
    entry = rows[0, joint]
    offset = np.asarray(edit.get("pitch_reference_offset_m", edit["release_offset_m"]))
    progress = smoothstep(np.linspace(0., 1., len(rows)))
    angles = entry + edit["forearm_scale"] * (rows[:, joint] - entry)
    return _whisk_roll_path(rows, solver, angles, progress[:, None] * offset)


def present_forearm(rows, split, solver, edit):
    """Fade the forearm correction while optionally retaining the pitch correction."""
    joint = KAINA_COMMAND_NAMES.index("right_forearm")
    back = np.deg2rad(edit["present_forearm_back_deg"])
    weight = np.r_[smoothstep(np.linspace(0., 1., split+1)),
                   smoothstep(np.linspace(1., 0., len(rows)-split))[1:]]
    angles = rows[:, joint] + back * weight
    result = _whisk_roll_path(rows, solver, angles, np.zeros((len(rows), 3)))
    if pitch_back := edit.get("present_pitch_back_deg"):
        pitch = KAINA_COMMAND_NAMES.index("right_wrist_pitch")
        if edit.get("hold_release_pitch"):
            weight[split:] = 1.
            result[-1] = rows[-1]
        pitches = result[:, pitch] + np.deg2rad(pitch_back) * weight
        offsets = np.zeros((len(rows), 3))
        if "pitch_reference_offset_m" in edit:
            # Apply translation after computing pitch so IK cannot change its baseline.
            delta = np.subtract(edit["release_offset_m"], edit["pitch_reference_offset_m"])
            offsets[split:] = smoothstep(np.linspace(0., 1., len(rows)-split))[:, None] * delta
        result = _whisk_roll_path(result, solver, angles, offsets, pitches=pitches)
    result[0] = rows[0]
    if not edit.get("hold_release_pitch"):
        result[-1] = rows[-1]
    return result


def _opening_phase(t):
    """Integrate a smooth velocity ramp over the first and last quarter."""
    ramp = .25
    edge = np.minimum(t, 1. - t)
    u = np.clip(edge / ramp, 0., 1.)
    distance = ramp * (u**3 - .5*u**4) + np.maximum(edge - ramp, 0.)
    half = distance / (1. - ramp)
    return np.where(t <= .5, half, 1. - half)


def edited_whisk_release(rows, solver, edit):
    t = np.linspace(0., 1., len(rows))
    progress = _opening_phase(t)
    if targets := edit.get("open_thumb_rad"):
        rows = rows.copy()
        # The fingers and forearm share one clock. The thumb completes its
        # travel slightly earlier, while the forearm is still turning.
        for joint in RIGHT_FINGERS:
            name = KAINA_COMMAND_NAMES[joint].removeprefix("right_thumb_")
            target = targets.get(name, rows[-1, joint])
            phase = progress
            if name == "mpa":
                phase = _opening_phase(np.minimum(t / edit.get("mpa_open_fraction", 1.), 1.))
            rows[:, joint] = rows[0, joint] + phase * (target - rows[0, joint])
    angle = edit.get("opening_forearm_rad", 0.)
    if not angle:
        return rows
    joint = KAINA_COMMAND_NAMES.index("right_forearm")
    angles = rows[0, joint] + angle * progress
    pitches = None
    if edit.get("hold_release_pitch"):
        pitches = np.full(len(rows), rows[0, KAINA_COMMAND_NAMES.index("right_wrist_pitch")])
    return _whisk_roll_path(rows, solver, angles, np.zeros((len(rows), 3)), pitches=pitches)


def _whisk_roll_path(rows, solver, angles, offsets, *, keep_yaw=True, pitches=None):
    joint = KAINA_COMMAND_NAMES.index("right_forearm")
    yaw = KAINA_COMMAND_NAMES.index("right_wrist_yaw")
    free = [j for j in ARM_INDICES[0] if j != joint and (not keep_yaw or j != yaw)]
    if pitches is not None:
        pitch = KAINA_COMMAND_NAMES.index("right_wrist_pitch")
        free.remove(pitch)
        low, high = solver.command_limits.get(pitch, (-3.14, 3.14))
        if not np.all((low <= pitches) & (pitches <= high)):
            raise GraspNotConverged("茶筅の設置補正が右手首のピッチ可動範囲を超えました")
    bounds = np.array([solver.command_limits.get(j, (-3.14, 3.14)) for j in free]).T
    minimum, maximum = solver.command_limits.get(joint, (-3.14, 3.14))
    result = rows.copy()
    for i, angle in enumerate(angles):
        rolled = rows[i].copy()
        rolled[joint] = angle
        if pitches is not None:
            rolled[pitch] = pitches[i]
        goal = solver.forward(rolled)[0]
        goal[:3, 3] = solver.forward(rows[i])[0, :3, 3] + offsets[i]
        seed = result[max(0, i-1)].copy()
        # Keep the taught wrist yaw and the scaled forearm. The remaining
        # joints prioritize palm position and follow the rolled orientation.
        pose_row = rolled.copy()
        def residual(angles):
            pose_row[free] = angles
            return solver.error(solver.forward(pose_row)[0], goal, .01 if keep_yaw else .001)
        fit = least_squares(residual, np.clip(seed[free], *bounds), bounds=bounds)
        pose_row[free] = fit.x
        if np.linalg.norm(residual(fit.x)[:3]) > .002 or not minimum <= rolled[joint] <= maximum:
            raise GraspNotConverged("茶筅の設置補正が右腕の可動範囲を超えました")
        result[i, :7] = pose_row[:7]
    return result


def limit_whisk_opening_speed(times, rows, begin, end, edit):
    if "mpa_speed_rad_s" in edit:
        joint = KAINA_COMMAND_NAMES.index("right_thumb_mpa")
        minimum = np.abs(np.diff(rows[begin:end+1, joint])) / edit["mpa_speed_rad_s"]
        # One interval for the full gesture preserves the acceleration curves.
        interval = max(minimum.max(), np.diff(times[begin:end+1]).max())
        end_time = times[begin] + (end - begin) * interval
        times[end+1:] += end_time - times[end]
        times[begin:end+1] = np.linspace(times[begin], end_time, end - begin + 1)


def pace_whisk_withdrawal(times, rows, solver, opened, edit):
    speed = edit.get("withdraw_ee_speed_m_s")
    if speed is None:
        return
    mid = opened + (len(rows) - opened - 1) // 2
    xyz = np.array([solver.forward(row)[0, :3, 3] for row in rows[opened+1:mid+1]])
    intervals = np.diff(times)
    stretch = np.ones_like(intervals)
    required = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / (speed * intervals[opened+1:mid])
    # Ease the slowdown into neighboring samples on both sides of each corner.
    for index, factor in enumerate(required, start=opened+1):
        if factor > 1.:
            lo, hi = max(opened+1, index-4), min(len(intervals), index+5)
            weight = .5 + .5*np.cos(np.pi*(np.arange(lo, hi)-index)/5.)
            stretch[lo:hi] = np.maximum(stretch[lo:hi], 1. + weight*(factor-1.))
    times[1:] = times[0] + np.cumsum(intervals * stretch)


def apply_whisk_hold(times, opened, edit):
    if "open_hold_s" in edit:
        times[opened+1:] += edit["open_hold_s"] - (times[opened+1] - times[opened])


def edited_whisk_retreat(rows, start, solver, edit, before_open):
    result = rows.copy()
    mid = (len(rows)-1)//2
    first = 0
    if "pullback_m" in edit:
        # The first two identical commands span the timed open-hand dwell.
        result[:2] = start
        joint = KAINA_COMMAND_NAMES.index("right_forearm")
        raised = 1
        if lift_m := edit.get("after_open_lift_m"):
            raised += mid // 5
            lift = np.tile(start, (raised, 1))
            phase = smoothstep(np.linspace(0., 1., raised))
            offset = phase[:, None] * np.array([0., 0., lift_m])
            result[1:raised+1] = _whisk_roll_path(lift, solver, lift[:, joint], offset)
        pulled = raised + mid // 4
        first = pulled + mid // 3
        pull = np.tile(result[raised], (pulled-raised+1, 1))
        phase = smoothstep(np.linspace(0., 1., len(pull)))
        offset = phase[:, None] * np.array([-edit["pullback_m"], 0., 0.])
        result[raised:pulled+1] = _whisk_roll_path(pull, solver, pull[:, joint], offset)
        unwind = np.tile(result[pulled], (first-pulled+1, 1))
        phase = smoothstep(np.linspace(0., 1., len(unwind)))
        angles = start[joint] + phase * (before_open[joint] - start[joint])
        result[pulled:first+1] = _whisk_roll_path(unwind, solver, angles, np.zeros((len(unwind), 3)))
        start = result[first].copy()
    origin = solver.forward(start)[0]
    end = solver.forward(before_open)[0]
    end[:3, 3] = origin[:3, 3] + np.asarray(edit["withdraw_offset_m"])
    for i, goal in enumerate(interpolate_pose(origin, end, smoothstep(np.linspace(0., 1., mid-first+1))), start=first):
        seed = start if i == first else result[i-1]
        result[i, :19] = start[:19]
        result[i, :7] = solver.solve(goal, start, seed, 0, position_tolerance_m=.0005)[0][:7]
    blend = smoothstep(np.linspace(0., 1., len(rows)-mid))[:, None]
    result[mid:, :19] = result[mid, :19] + blend * (rows[-1, :19] - result[mid, :19])
    if "pullback_m" in edit:
        # Round the internal corners before retiming. Match the incoming and
        # outgoing joint velocities instead of easing to rest at each waypoint.
        radius = min(pulled - raised - 1, (first - pulled - 1)//2, (mid - first - 1)//2, 5)
        if radius >= 2:
            for corner in (pulled, first, mid):
                lo, hi = corner - radius, corner + radius
                span = hi - lo
                arm = result[:, :7]
                t = np.linspace(0., 1., span + 1)[:, None]
                v0 = arm[lo] - arm[lo-1]
                v1 = arm[hi+1] - arm[hi]
                arm[lo:hi+1] = ((1 - 3*t**2 + 2*t**3)*arm[lo] + (3*t**2 - 2*t**3)*arm[hi]
                                + span*((t - 2*t**2 + t**3)*v0 + (t**3 - t**2)*v1))
    return result


def recorded_whisk_finish(source, commands, release, opened, last, shift, solver, start, *, pullback_m=0.):
    """Track the bowl through opening, fading its translation during withdrawal."""
    rows, times, knots = taught.recorded_playback(source, commands, release, last)
    boundary = knots[opened-release]
    weights = np.ones(len(rows))
    weights[boundary:] = 1.-smoothstep(np.clip((times[boundary:]-times[boundary]) /
                                              (times[-1]-times[boundary]) * 2, 0., 1.))
    previous = start
    for i in np.flatnonzero(weights > 0):
        if np.linalg.norm(shift) < 1e-8:
            break
        goal = solver.forward(rows[i])[0].copy()
        goal[:3, 3] += weights[i]*shift
        rows[i, :7] = solver.solve(goal, rows[i], previous, 0, position_tolerance_m=.0005)[0][:7]
        previous = rows[i]
    # Start exactly at the accepted handoff, including any live EE alignment.
    alpha = 1.-smoothstep(np.clip(times/.6, 0., 1.))
    rows[:, :19] += alpha[:, None]*(start[:19]-rows[0, :19])
    rows[0] = start
    if pullback_m:
        # Insert a straight withdrawal at the open pose. Keep the displacement
        # during the initial sideways motion, then fade into the recorded path.
        count = int(np.ceil(1.5 * source["fps"]))
        elapsed = times[boundary+1:] - times[boundary]
        weights = np.r_[smoothstep(np.linspace(0., 1., count+1))[1:],
                        1.-smoothstep(np.clip((elapsed-.5)/1.5, 0., 1.))]
        rows = np.insert(rows, boundary+1, np.tile(rows[boundary], (count, 1)), axis=0)
        times = np.r_[times[:boundary+1], times[boundary]+np.arange(1,count+1)/source["fps"],
                      times[boundary+1:]+count/source["fps"]]
        for i, weight in enumerate(weights, boundary+1):
            if weight <= 0.:
                break
            goal = solver.forward(rows[i])[0].copy()
            goal[0, 3] -= pullback_m * weight
            prev = rows[i-1]
            rows[i,:7] = solver.solve(goal, rows[i], prev, 0, position_tolerance_m=.00015)[0][:7]
        # Spread the preview frames over the extra motion without changing
        # ceremony frame numbers or the recorded release boundary.
        knots[opened-release:] = np.rint(np.linspace(boundary, len(rows)-1, last-opened+1)).astype(int)
    return rows, times, knots, boundary


def place_chasen(job, config, commands, times, palms, start, motion, *, use_taught_bowl=False):
    rule = config["chasen_placement"]
    rate = rule.get("motion_edit", {}).get("playback_rate", 1.)
    release_rate = rate * rule.get("motion_edit", {}).get("release_speedup", 1.)
    first, last = rule["first_frame"], rule["last_frame"]
    view_bowl, view_whisk = rule["bowl_observe_frame"], rule["whisk_observe_frame"]
    release = rule["release_frame"]
    opened = rule.get("opened_frame", last)
    if not 0 <= first < view_bowl < view_whisk < release < opened <= last < len(commands):
        raise ValueError("茶筅を置く教示区間が無効です")
    yaw = commands[first:release+1, KAINA_COMMAND_NAMES.index("right_wrist_yaw")]
    limits = dict(config["ik"].get("command_joint_limits_rad", {}))
    yaw_min, yaw_max = limits.get("right_wrist_yaw", (-3.14, 3.14))
    limits["right_wrist_yaw"] = (max(yaw_min, yaw.min()), min(yaw_max, yaw.max()))
    solver = TablePinocchioIK(np.eye(4), dict(config["ik"], command_joint_limits_rad=limits))
    source = rule.get("reference")
    landmarks = taught.whisk_placement_landmarks(config) if source else None
    reference_path = _measured_whisk_path(config, commands, solver, landmarks)
    reference = dict(frame=view_whisk, ee_from_bowl_m=reference_path[0, :3, 3].tolist(),
                     ee_quaternion_xyzw=Rotation.from_matrix(reference_path[0, :3, :3]).as_quat().tolist())
    if not source:
        reference = rule["reference_approach"]
    reference_release = dict(frame=release, ee_from_bowl_m=reference_path[-1, :3, 3].tolist(),
                             ee_quaternion_xyzw=Rotation.from_matrix(reference_path[-1, :3, :3]).as_quat().tolist())
    fingers = start[RIGHT_FINGERS]
    carry = taught_replay.rejoin_section(commands[first:view_bowl+1], start, config["rejoin_frames"])
    carry[:, RIGHT_FINGERS] = fingers
    recorded = rule.get("recorded_release", False)
    if recorded:
        carry, clock, indices = taught_replay.recording_path(source, commands, times, first, carry, start, 0)
        carry[:, RIGHT_FINGERS] = fingers
        motion.segment("chasen_carry", carry, clock, first_frame=first, preview_indices=indices)
    else:
        motion.segment("chasen_carry", carry, times[first:view_bowl+1] / rate, first_frame=first)
    reference_bowl = np.asarray(landmarks["bowl"]["xyz_m"] if landmarks else rule["reference_bowl_opening_xyz_m"])
    recorded_center = rule.get("reference_bowl_center")
    if use_taught_bowl:
        bowl = dict(source="teaching", opening_xyz_m=reference_bowl.tolist())
        bowl_opening, bowl_shift = reference_bowl, np.zeros(3)
        center = np.asarray(recorded_center["xyz_m"]) if recorded_center else reference_bowl
        radius = landmarks["bowl"]["radius_m"]
    else:
        bowl = taught_replay.observe_bowl(job, config, taught.grasp_profile(config, "live")["grasps"]["left-cup"],
                                         "left-cup", after_ns=motion.last_receipt["sent_ns"], allow_contents=True)
    if not use_taught_bowl and recorded_center is not None:
        center = _bowl_center(bowl)
        bowl_shift = center - recorded_center["xyz_m"]
        # Translate the taught bowl and palm together. Only the body center is measured live.
        bowl_opening = reference_bowl + bowl_shift
        radius = landmarks["bowl"]["radius_m"]
    elif not use_taught_bowl:
        center, rim, radius = _bowl_opening(bowl)
        bowl_opening = np.r_[center[:2], rim]
        if landmarks:
            rim_fit = bowl["quality"].get("opening", {})
            bowl_opening = np.asarray(rim_fit.get("xyz_m"), dtype=float)
            radius = rim_fit.get("radius_m", 0.)
            if (bowl_opening.shape != (3,) or not np.all(np.isfinite(bowl_opening))
                    or not .04 < radius < .085 or not np.linalg.norm(bowl_opening - np.r_[center[:2], rim]) < .5*radius):
                raise ObservationUnavailable("茶巾の入った茶碗の開口径をD435で確認できませんでした")
        bowl_shift = bowl_opening - reference_bowl
    preview.position_warning(motion, bowl, "所作12の茶碗", bowl_shift, rule["max_shift_m"])
    opening = radius - rule["rim_margin_m"]

    start = np.asarray(motion.last_receipt["command"])
    # Translate the planned path. Clearance and release are checked against
    # palm poses calculated independently from the source joint measurements.
    section = commands[view_bowl:release+1].copy()
    section[:, RIGHT_FINGERS] = fingers
    placement = dict(side="right", approach_frame=view_bowl, recorded_until_frame=release)
    section = taught_replay.retarget_grasp_section(section, palms[view_bowl:release+1], view_bowl, start,
                                                   placement, bowl_shift, view_whisk-view_bowl, solver)
    section = taught_replay.rejoin_section(section, start, config["rejoin_frames"])
    split = view_whisk - view_bowl
    edit = rule.get("motion_edit", {})
    adjusted = edit.get("present_forearm_back_deg", 0.)
    present_times = times[view_bowl:view_whisk+1]
    if adjusted:
        section[split:, 19:] = section[split, 19:]
        section[split:] = edited_whisk_approach(section[split:], solver, edit)
        section = present_forearm(section, split, solver, edit)
        present_times = limited_times(section[:split+1], present_times, .45)
    if recorded:
        dense, clock, indices = taught_replay.recording_path(source, commands, times, view_bowl, section, start, 0)
        dense[:, RIGHT_FINGERS] = fingers
        cut = indices[split]
        motion.segment("chasen_present", dense[:cut+1], clock[:cut+1], first_frame=view_bowl,
                       preview_indices=indices[:split+1])
    else:
        motion.segment("chasen_present", section[:split+1], present_times / rate, first_frame=view_bowl)
    from_teaching = rule.get("held_whisk_source") == "teaching"
    pose_only = rule.get("release_pose_only", False)
    if pose_only:
        whisk = None
    elif from_teaching:
        axis = np.asarray(landmarks["release"]["axis_xyz"])
        approach_whisk = HeldWhisk.from_teaching(reference_path[0], reference_bowl, landmarks["approach"], rule, axis)
        whisk = HeldWhisk.from_teaching(reference_path[-1], reference_bowl, landmarks["release"], rule, axis)
        path_models = (approach_whisk.toward(whisk, w) for w in np.linspace(0., 1., len(reference_path)))
        measured_palm, stamp = _settled_whisk_palm(config, motion, solver)
        held = dict(source="teaching", session=source["session"], episode=source["episode"],
                    approach_landmark_ns=landmarks["approach"]["stamp_ns"], landmark_ns=landmarks["release"]["stamp_ns"],
                    palm_observed_ns=stamp)
    else:
        whisk, held, measured_palm = _observe_whisk(job, config, motion, solver, bowl, landmarks)
        approach_whisk = whisk
        path_models = [whisk] * len(reference_path)
    start = np.asarray(motion.last_receipt["command"])
    reference_path[:, :3, 3] += bowl_opening
    goal = reference_path[-1]
    if not pose_only:
        _check_whisk_clearance(measured_palm, approach_whisk, bowl_opening, opening, rule)
        for pose, model in zip(reference_path, path_models):
            _check_whisk_clearance(pose, model, bowl_opening, opening, rule)
    approach = np.tile(start, (len(reference_path), 1))
    arm = ARM_INDICES[0]
    approach[:, arm] = section[split:, arm]
    approach = taught_replay.rejoin_section(approach, start, config["rejoin_frames"])
    if edit:
        if not adjusted:
            approach = edited_whisk_approach(approach, solver, edit)
        goal = solver.forward(approach[-1])[0]
    if recorded:
        approach = dense[cut:]
        goal = solver.forward(approach[-1])[0]
        motion.segment("chasen_above_bowl", approach, limited_times(approach, clock[cut:], .45),
                       first_frame=view_whisk, preview_indices=indices[split:]-cut)
    else:
        approach_times = limited_times(approach, times[view_whisk:release+1], .45)
        motion.segment("chasen_above_bowl", approach, approach_times / rate, first_frame=view_whisk)
    feedback, actual = _whisk_release_feedback(motion, config, solver, goal, whisk, bowl_opening, opening)
    report = dict(bowl=bowl, release_check=feedback, bowl_shift_m=bowl_shift.tolist(), reference_approach=reference,
                  reference_release=reference_release,
                  target_ee_quaternion_xyzw=Rotation.from_matrix(goal[:3, :3]).as_quat().tolist(),
                  wrist_yaw_command_range_rad=list(limits["right_wrist_yaw"]),
                  target_ee_from_bowl_m=(goal[:3, 3]-bowl_opening).tolist(), target_ee_xyz_m=goal[:3, 3].tolist())
    if not pose_only:
        report.update(held_whisk=held, estimated_opening_radius_m=opening, whisk_in_palm_m=whisk.offset.tolist(),
                      axis_in_palm=whisk.axis.tolist(), bristle_tip_in_palm_m=whisk.bristle_tip.tolist(),
                      measured_approach_ee_from_bowl_m=(measured_palm[:3, 3] - bowl_opening).tolist(),
                      measured_approach_ee_quaternion_xyzw=Rotation.from_matrix(measured_palm[:3, :3]).as_quat().tolist())
    if recorded_center is not None:
        report["placement_anchor"] = dict(landmark="bowl_center", xyz_m=center.tolist(),
                                          recorded=recorded_center, target_ee_from_center_m=(goal[:3, 3]-center).tolist(),
                                          estimated_opening_xyz_m=bowl_opening.tolist(), radius_source="teaching")
    path = step_dir(job) / "chasen-placement.json"
    if source:
        frames = dict(source["frame_pairs"])
        report["teaching"] = dict(session=source["session"], episode=source["episode"],
                                  mcap_sha256=landmarks["mcap_sha256"], bowl=landmarks["bowl"],
                                  source_release_frame=frames[release], fps=source["fps"],
                                  release_axis_xyz=landmarks["release"].get("axis_xyz"))
    write(path, report)
    feedback = _align_whisk(motion, config, solver, goal, whisk, bowl_opening, opening, actual, report, path)
    if (not pose_only and not from_teaching and feedback and feedback["stable"]
            and (landmarks or not _bristles_fit(feedback, rule))):
        # The plastic whisk sits close to the lip. Verify the bristles again
        # in the stopped release pose, including any slip during the approach.
        whisk, shot, _ = _observe_whisk(job, config, motion, solver, bowl, landmarks)
        report["before_release_observation"] = feedback
        report["release_whisk"] = shot
        feedback, _ = _whisk_release_feedback(motion, config, solver, goal, whisk, bowl_opening, opening,
                                              after_ns=shot["monotonic_ns"])
        report["release_check"] = feedback
        write(path, report)
    if feedback is None:
        raise ObservationUnavailable("茶筅を離す位置の新しい掌の実測を取得できませんでした")
    if not feedback["stable"]:
        raise ObservationUnavailable("茶筅を離す前に右掌の静止を確認できませんでした")
    if not feedback["ready"]:
        margin = feedback["opening_margin_m"]
        raise GraspNotConverged(f"茶筅の穂先の向き・茶碗の開口との位置・縁とのすき間を確認できませんでした"
                                f"（開口内の水平余裕 {1000*margin:.1f} mm、縁からの高さ "
                                f"{1000*feedback['clearance_m']:.1f} mm）。指を閉じたまま停止しました")

    start = np.asarray(motion.last_receipt["command"])
    if recorded:
        rows, clock, knots, boundary = recorded_whisk_finish(
            source, commands, release, opened, last, bowl_shift, TablePinocchioIK(np.eye(4), config["ik"]), start,
            pullback_m=rule.get("after_release_pullback_m", 0.))
        clock = limited_times(rows[:, :7], clock, config["execution"]["max_speed_rad_s"] or .8)
        motion.segment("chasen_release_in_bowl", rows[:boundary+1], clock[:boundary+1], first_frame=release,
                       preview_indices=knots[:opened-release+1])
        motion.segment("chasen_retreat", rows[boundary:], clock[boundary:]-clock[boundary], first_frame=opened,
                       preview_indices=knots[opened-release:]-boundary)
        return report
    opening_motion = np.tile(start, (opened-release+1, 1))
    opening_motion[:, RIGHT_FINGERS] = fit_finger_release(commands[release:opened+1, RIGHT_FINGERS], fingers)
    opening_times = times[release:opened+1]
    if edit:
        opening_motion = edited_whisk_release(opening_motion, solver, edit)
        opening_times = limited_times(opening_motion, opening_times, .45)
        limit_whisk_opening_speed(opening_times, opening_motion, 0, len(opening_motion)-1, edit)
    motion.segment("chasen_release_in_bowl", opening_motion, opening_times / release_rate, first_frame=release)

    start = np.asarray(motion.last_receipt["command"])
    if opened < last:
        retreat = taught_replay.rejoin_section(commands[opened:last+1], start, config["rejoin_frames"])
        retreat_times = times[opened:last+1]
        if edit:
            retreat = edited_whisk_retreat(retreat, start, solver, edit, opening_motion[0])
            retreat_times = limited_times(retreat, retreat_times, .45)
            pace_whisk_withdrawal(retreat_times, retreat, solver, 0, edit)
            retreat_times /= release_rate
            apply_whisk_hold(retreat_times, 0, edit)
        motion.segment("chasen_retreat", retreat, retreat_times, first_frame=opened)
        return report
    weight = smoothstep(np.linspace(0., 1., last-release+1))[:, None]
    retreat = start + weight * (commands[last] - start)
    retreat[-1] = commands[last]
    motion.segment("chasen_retreat", retreat, retime(retreat, fps=config["reference"]["fps"], rate=1., speed=.55))
    return report
