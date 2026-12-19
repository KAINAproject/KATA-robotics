"""Stop-and-measure D435 feedback for the two right-hand IK approaches."""
from time import monotonic_ns

import numpy as np

from kata import taught
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.grasp_geometry import GRASP_NAMES, GraspConvergence
from kata.modules import step_dir, write
from . import preview
from .bowl_placement import limit_palm_clock
from .kettle_return import fresh_feedback, settle_settings


def enabled(job, config, name):
    return (job["mode"] == "live" and job.get("args", {}).get("ik_grasp") == name
            and name in config.get("utensil_feedback", {}).get("targets", ())
            and getattr(job, "uses_startup_scene", False) is not True)


def anchor_for_approach(job, config, name, spec, after):
    if not enabled(job, config, name):
        shot = taught.observe_tool(job, config, name, after)
        if (job.get("args", {}).get("ik_grasp") == name
                and name in config.get("recorded_height_targets", ()) and name in {"chakin", "chasen"}):
            # Keep the taught height even when the approach uses a single observation.
            return taught.with_recorded_height(config, name, shot, spec["reference_object_xyz_m"])
        return shot
    shot = job.ask("observe-grasp-utensil", target=name, after_ns=after, utensil_feedback=True)
    taught.grasp_depth_xyz(config, name, spec, shot, job["run_id"])
    if shot.get("monotonic_ns", 0) <= after or len(shot.get("quality", {}).get("feedback_sequences", [])) != 3:
        raise ObservationUnavailable("接近前の道具位置を連続観測できません")
    return taught.with_recorded_height(config, name, shot, spec["reference_object_xyz_m"])


def checkpoints(positions, radii):
    distances = np.linalg.norm(positions - positions[-1], axis=1)
    # Stop just outside each radius, even with a coarse reference clock.
    stops = [int(np.flatnonzero(distances <= r)[0]) - 1 for r in radii]
    stops.append(len(positions) - 1)
    if min(np.diff([0] + stops)) < 1:
        raise GraspNotConverged("把持前の観測区間が不足しています")
    return stops


def stationary(motion, config, solver):
    gate = GraspConvergence(config["grasp_control"], None, config["execution"]["command_hz"])
    for q, stamp in fresh_feedback(motion, settle_settings(motion, config["execution"])):
        pose = solver.forward(q)[0]
        xyz = pose[:3, 3]
        if gate.update(stamp, xyz, rotation=pose[:3, :3])["converged"]:
            return xyz, stamp
    raise ObservationUnavailable("D435再観測前に右掌が静止しませんでした")


def observe(job, motion, config, solver, name, spec, anchor):
    before, stamp = stationary(motion, config, solver)
    cutoff = max(stamp, monotonic_ns())
    shot = job.ask("observe-grasp-utensil", target=name, after_ns=cutoff, utensil_feedback=True)
    xyz = taught.grasp_depth_xyz(config, name, spec, shot, job["run_id"])
    seq = shot.get("quality", {}).get("feedback_sequences", [])
    if (shot["session_id"] != anchor["session_id"] or shot.get("monotonic_ns", 0) <= cutoff
            or len(seq) != 3 or not anchor["sequence"] < seq[0] < seq[1] < seq[2] == shot["sequence"]
            or shot.get("selection") == "initial_fallback"):
        raise ObservationUnavailable("新しいD435連続観測を確認できません")
    sample = next(fresh_feedback(motion, config["execution"], after=shot["monotonic_ns"]), None)
    if sample is None or not 0 <= sample[1]-shot["monotonic_ns"] <= config["cameras"]["max_age_ms"]*1e6:
        raise ObservationUnavailable("D435と右掌の実測時刻が一致しません")
    actual = solver.forward(sample[0])[0, :3, 3]
    if np.linalg.norm(actual-before) > .002:
        raise ObservationUnavailable("D435再観測中に右掌が移動しました")
    return xyz, actual, sample, shot


def shifted(solver, rows, offset):
    if not np.any(offset):
        return rows.copy()
    result = rows.copy()
    for i, q in enumerate(rows):
        goal = solver.forward(q)[0].copy()
        goal[:3, 3] += offset
        result[i] = solver.solve(goal, q, q, 0, position_tolerance_m=.0005)[0]
        if np.max(np.abs(result[i]-q)) > np.deg2rad(8):
            raise GraspNotConverged("把持補正の関節変位が大きすぎます")
    return result


def approach(job, config, motion, solver, name, spec, anchor, path, stamps, first, indices=None):
    rule = config["utensil_feedback"]
    label = GRASP_NAMES[name]
    original = np.asarray(anchor.get("measured_xyz_m", anchor["xyz_m"]))
    nominal = np.stack([solver.forward(row)[0, :3, 3] for row in path])
    stops = checkpoints(nominal, rule["checkpoints_m"])
    offset = np.zeros(3)
    begin, used = 0, 0.
    log = []
    artifact = step_dir(job) / "utensil-feedback.json"
    for end in stops:
        rows = shifted(solver, path[begin:end+1], offset)
        clock = stamps[begin:end+1]
        if begin:
            rows[0] = motion.last_receipt["command"]
            clock = limit_palm_clock(rows, clock, solver, 0, rule["speed_m_s"], rule["joint_speed_rad_s"])
            motion.segment("utensil_approach", rows, clock)
        else:
            knots = None if indices is None else indices[indices <= end]
            motion.segment("taught_reference", rows, clock, first_frame=first, preview_indices=knots)
        available = 2
        for attempt in range(3):  # initial read and at most two intermediate adjustments
            entry = dict(target=name, index=end, attempt=attempt, status="observing")
            log.append(entry)
            write(artifact, log)
            xyz, actual, sample, shot = observe(job, motion, config, solver, name, spec, anchor)
            change = xyz - original
            motion_change = taught.motion_anchor_xyz(config, name, change, np.zeros(3))
            error = nominal[end] + motion_change - actual
            lateral = np.linalg.norm(error[:2])
            entry.update(status="blocked", observed_ns=shot["monotonic_ns"], measured_ns=sample[1],
                         object_xyz_m=xyz.tolist(), palm_xyz_m=actual.tolist(), error_m=error.tolist(),
                         shift_m=change.tolist(), quality=shot["quality"])
            write(artifact, log)
            if name == "chasen":
                axis = np.asarray(shot["quality"]["upper_minus_lower_m"])
                tilt = np.linalg.norm(axis - anchor["quality"]["upper_minus_lower_m"])
                if not np.isfinite(tilt) or tilt > rule["max_whisk_shape_change_m"]:
                    raise GraspNotConverged("茶筅の上下の点群が変化しました。傾きまたは遮蔽を確認してください")
            if not np.isfinite(error).all():
                raise ObservationUnavailable(f"{label}の把持誤差が不正です")
            movement = np.linalg.norm(motion_change)
            if movement > rule["max_object_shift_m"]:
                raise GraspNotConverged(f"{label}の位置が接近前から{movement*1000:.1f} mm変化しました")
            remaining = rule["max_total_m"] - used
            reachable = min(remaining, available * rule["max_step_m"])
            if (end == stops[-1] or available == 0 or lateral <= rule["xy_tolerance_m"]
                    or lateral > reachable + rule["xy_tolerance_m"] or abs(error[2]) > rule["z_tolerance_m"]):
                warning = preview.residual_warning(motion, sample[1], label + "の接近",
                    ("水平誤差", lateral*1000, rule["xy_tolerance_m"]*1000, "mm"),
                    ("高さの差", error[2]*1000, rule["z_tolerance_m"]*1000, "mm"))
                if warning and end == stops[-1]:
                    motion.hold_grip_ns = sample[1]
                entry.update(status="accepted", warning=warning)
                write(artifact, log)
                break
            available -= 1
            step = min(rule["max_step_m"], remaining, lateral)
            used += step
            offset[:2] += error[:2] * (step / lateral)
            start = np.asarray(motion.last_receipt["command"])
            target = shifted(solver, path[end:end+1], offset)[0]
            t = np.linspace(0., 1., 31)
            correction = start + (t*t*(3-2*t))[:, None]*(target-start)
            clock = limit_palm_clock(correction, t*.6, solver, 0, .012, .15)
            entry.update(status="correcting", offset_m=offset.tolist())
            write(artifact, log)
            motion.segment("utensil_alignment", correction, clock)
        else:
            raise GraspNotConverged(f"{label}の把持位置を確認できませんでした")
        begin = end
    return sample, taught.with_recorded_height(config, name, shot, spec["reference_object_xyz_m"]), offset
