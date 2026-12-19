"""Terminal grasp correction in the fixed D435 object frame, after the taught IK reach."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from policies.reference_replay.pinocchio_ik import ARM_INDICES, IKError
from policies.reference_replay.segments import smoothstep

from kata import taught
from kata.chasen_dp3 import object_frame
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.grasp_geometry import GraspConvergence
from kata.modules import step_dir, write
from . import preview, whisk_entry
from .kettle_return import fresh_feedback, settle_settings

MODELS = Path(__file__).resolve().parents[2] / "library/references/vs12"
TOOLS = {"kettle": 3, "chakin": 9, "chasen": 11, "caddy": 13}
MIN_HEIGHT = {"chakin": .085, "chasen": .061}
TOLERANCE = .005
STEP = .0025
PERIOD = .1
MAX_UPDATES = 40


def enabled(job, config, name):
    return job["mode"] == "live" and name in TOOLS and name + "_vs12" in config


def load_model(name, rule):
    if name not in TOOLS or rule["action_id"] != TOOLS[name]:
        raise ValueError("12次元VSの所作と道具が一致しません")
    model = json.loads(taught.checked(MODELS / (name + ".json"), rule["sha256"]).read_bytes())
    if (model["schema"] != "kata-vs12-v1" or model["target"] != name
            or model["input"] != "p_mm+rotation_row_major" or model["output"] not in ("delta", "goal")):
        raise ValueError("12次元VSのモデル形式が不正です")
    for key, shape in {"mean": (12,), "scale": (12,), "coef": (12, 3), "bias": (3,),
                       "median_mm": (3,), "pregrasp_mm": (3,), "pregrasp_rotation": (3, 3)}.items():
        value = np.asarray(model[key], float)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"12次元VSの重みが不正です　{key}")
        model[key] = value
    minimum = rule.get("min_ee_height_m", 0.)
    if np.any(model["scale"] <= 0) or not MIN_HEIGHT.get(name, 0.) <= minimum < .5:
        raise ValueError("12次元VSのスケールまたは最低高さが不正です")
    return model


@dataclass
class Frame:
    origin: np.ndarray
    axes: np.ndarray
    offset: float
    minimum: float | None
    settled_spread_m: float = .0015

    def height(self, xyz):
        return float(xyz @ self.axes[:, 2] + self.offset)

    def project(self, xyz, margin=.002):
        if self.minimum is None:
            return xyz
        return xyz + self.axes[:, 2] * max(0., self.minimum + margin - self.height(xyz))

    def check(self, xyz, *, measured_goal=None):
        if not np.isfinite(xyz).all():
            raise ObservationUnavailable("12次元VSの掌位置が不正です")
        if self.minimum is not None and self.height(xyz) < self.minimum:
            # Clearance is independent of the horizontal distance to the command.
            if measured_goal is not None and self.height(xyz) >= self.minimum - TOLERANCE:
                return
            raise GraspNotConverged(f"把持前のEE高さが不足しています（{self.height(xyz)*1000:.1f} mm）")

    def root(self, mm):
        return self.origin + self.axes @ (mm * .001)


def observation(shot, rule, after):
    # with_recorded_height only changes the IK reference. VS needs the actual D435 Z.
    try:
        origin = np.asarray(shot.get("measured_xyz_m", shot["xyz_m"]), float)
        plane = shot["quality"]["table_plane"]
        axes, _ = object_frame(origin, plane)
        offset = float(plane["plane_offset"])
        if (origin.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite(offset)
                or shot["source"] != "fixed_depth" or shot["camera"] != "d435"
                or shot["monotonic_ns"] <= after or shot.get("selection") == "initial_fallback"):
            raise ValueError
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise ObservationUnavailable("12次元VSには新しいD435の道具位置と卓上面が必要です") from exc
    return Frame(origin, axes, offset, rule.get("min_ee_height_m"))


def predict(model, frame, measured):
    """A single measured palm transform. Return the unconstrained final XYZ in metres."""
    position = (measured[:3, 3] - frame.origin) @ frame.axes * 1000.
    rotation = frame.axes.T @ measured[:3, :3]
    x = np.r_[position, rotation.ravel()]
    mm = (x - model["mean"]) / model["scale"] @ model["coef"] + model["bias"]
    if model["output"] == "delta":
        mm += position
    return frame.root(mm)


def cap(delta, limit):
    return delta * min(1., limit / max(np.linalg.norm(delta), 1e-12))


def ik_path(solver, hand, path, clock, frame, model):
    """Blend the final part of the recorded reach onto a training-set pregrasp, still open."""
    from .bowl_placement import limit_palm_clock
    if model["target"] == "chasen":
        return whisk_entry.path_to_entry(solver, path, clock, frame, model)
    poses = np.stack([solver.forward(q)[hand] for q in path])
    xyz = poses[:, :3, 3]
    pregrasp = frame.project(frame.root(model["pregrasp_mm"]), .006)
    shift = pregrasp - xyz[-1]
    turn = Rotation.from_matrix(frame.axes @ model["pregrasp_rotation"] @ poses[-1, :3, :3].T).as_rotvec()
    if np.linalg.norm(shift) > .12 or np.linalg.norm(turn) > 1.4:
        raise GraspNotConverged("12次元VSの接近位置と教示姿勢が大きく異なります")
    distance = np.r_[np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)[::-1])[::-1], 0.]
    weights = smoothstep(np.clip(1. - distance / min(.14, max(distance[0], .001)), 0., 1.))
    arm = ARM_INDICES[hand]
    rows = path.copy()
    frame.check(xyz[0])
    for i in range(1, len(rows)):
        goal = poses[i].copy()
        goal[:3, 3] = frame.project(xyz[i] + weights[i] * shift)
        if weights[i] or not np.array_equal(goal[:3, 3], xyz[i]):
            goal[:3, :3] = Rotation.from_rotvec(weights[i] * turn).as_matrix() @ poses[i, :3, :3]
            seed = rows[i].copy()
            seed[arm] = rows[i-1, arm] + path[i, arm] - path[i-1, arm]
            try:
                solved = solver.solve(goal, path[i], seed, hand, position_tolerance_m=.0005)[0]
            except IKError:
                # Retain the normal joint and angle limits near the edge of the workspace.
                solved = solver.solve(goal, path[i], seed, hand, rotation_weight=.025,
                                      position_tolerance_m=.001 if i == len(rows)-1 else .002)[0]
            rows[i, arm] = solved[arm]
        if frame.minimum is not None:
            for fraction in (.25, .5, .75, 1.):
                q = rows[i-1] + fraction * (rows[i] - rows[i-1])
                frame.check(solver.forward(q)[hand, :3, 3])
    # Preserve the teaching clock except where the added IK travel needs more time.
    start = max(0, int(np.flatnonzero(weights)[0]) - 1)
    times = limit_palm_clock(rows, np.asarray(clock, float), solver, hand, .23, 1.2)
    times[start:] = limit_palm_clock(rows[start:], times[start:], solver, hand, .08, .8)
    return rows, times, pregrasp


def solve_step(solver, hand, command, nominal, xyz, frame):
    """Damped translation-priority IK within a 2 degree cone around the entry command."""
    pose = solver.forward(command)[hand]
    start = pose[:3, 3]
    arm = ARM_INDICES[hand]
    bounds = np.array([solver.command_limits.get(i, (-3.14, 3.14)) for i in arm]).T
    jac = solver.jacobian(command, hand)
    rot = Rotation.from_matrix(nominal @ pose[:3, :3].T).as_rotvec()
    candidates = []
    for weight in (.12, .035, .008, .001):
        j = jac.copy()
        j[3:] *= weight
        residual = np.r_[xyz - start, weight * rot]
        for damping in (.006, .025):
            dq = np.linalg.solve(j.T @ j + damping**2 * np.eye(7), j.T @ residual)
            dq *= min(1., .045 / max(abs(dq).max(), 1e-10))
            for factor in (1., .5, .25):
                trial = command.copy()
                trial[arm] += factor * dq
                if np.any(trial[arm] < bounds[0]) or np.any(trial[arm] > bounds[1]):
                    continue
                result = solver.forward(trial)[hand]
                angle = Rotation.from_matrix(nominal @ result[:3, :3].T).magnitude()
                if angle > np.deg2rad(2.) or np.linalg.norm(result[:3, 3] - start) > STEP + .00005:
                    continue
                loss = np.linalg.norm(result[:3, 3] - xyz)**2 + (.009 * angle)**2
                candidates.append((loss, trial))
    for _, trial in sorted(candidates, key=lambda item: item[0]):
        samples = np.array([solver.forward(command + (trial-command)*k/5)[hand, :3, 3] for k in range(1, 6)])
        if (frame.minimum is None or min(map(frame.height, samples)) >= frame.minimum) and (
                np.max(np.linalg.norm(samples-start, axis=1)) <= STEP + .00005):
            return trial
    raise GraspNotConverged("12次元VSのIKで高さと姿勢を保てません")


def feedback(motion, config, solver, hand, frame, after, *, settle=False, goal=None):
    rules = dict(config["grasp_control"], settled_seconds=.3, settled_spread_m=frame.settled_spread_m, settled_radius_m=TOLERANCE)
    gate = GraspConvergence(rules, goal, config["execution"]["command_hz"])
    execution = config["execution"]
    if settle:
        # Allow the arm to finish following a step before evaluating the 300 ms dwell.
        execution = dict(execution, settle_seconds=max(2., execution["settle_seconds"]))
    samples = fresh_feedback(motion, settle_settings(motion, execution) if settle else execution, after=after)
    for q, stamp in samples:
        if np.shape(q) != (38,) or not np.isfinite(q).all():
            raise ObservationUnavailable("12次元VSの関節実測が不正です")
        pose = solver.forward(q)[hand]
        xyz = pose[:3, 3]
        frame.check(xyz, measured_goal=goal)
        if not settle:
            return q, stamp
        check = gate.update(stamp, xyz, rotation=pose[:3, :3])
        if goal is not None:
            preview.convergence(motion, stamp, check["distance_m"], TOLERANCE, final=check["converged"])
        if check["converged"]:
            return q, stamp
    if gate.last_ns is None:
        raise ObservationUnavailable("12次元VSの新しい関節実測がありません")
    raise GraspNotConverged("12次元VSの掌位置が安定しないため、指を開いたまま停止しました")


def approach(job, config, motion, solver, name, shot, path, clock, first, indices):
    rule = config[name + "_vs12"]
    model = load_model(name, rule)
    hand = int(name == "kettle")
    after = taught.tool_observation_cutoff(job, job["inputs"]["last_motion_receipt"]["sent_ns"])
    frame = observation(shot, rule, after)
    rows, times, pregrasp = ik_path(solver, hand, path, clock, frame, model)
    report = dict(target=name, model_sha256=rule["sha256"], anchor_m=frame.origin.tolist(),
                  anchor_ns=shot["monotonic_ns"], pregrasp_m=pregrasp.tolist(), updates=[], converged=False)
    if name in ("chakin", "chasen"):
        frame.settled_spread_m = .003
    output = step_dir(job) / f"{name}-vs12.json"
    write(output, report)
    motion.segment(name + "_vs12_ik", rows, times, first_frame=first, preview_indices=indices)
    first_command = solver.forward(np.asarray(motion.last_receipt["command"]))[hand]
    measured, stamp = feedback(motion, config, solver, hand, frame, motion.last_receipt["sent_ns"], settle=True)
    pose = solver.forward(measured)[hand]
    # Freeze the predicted endpoint at the IK handoff. Repeatedly adding the learned
    # pre-closure delta after moving would feed a commanded motion back into the model.
    raw = predict(model, frame, pose)
    whisk = name == "chasen"
    goal = whisk_entry.grip(frame, raw) if whisk else frame.project(raw)
    frame.check(goal)
    report.update(entry_m=pose[:3, 3].tolist(), predicted_m=raw.tolist(), target_xyz_m=goal.tolist(),
                  entry_ns=stamp, entry_rotation=pose[:3, :3].tolist(), axes=frame.axes.tolist(),
                  plane_offset=frame.offset, min_ee_height_m=frame.minimum)
    write(output, report)
    entry_error = np.linalg.norm(pose[:3, 3] - pregrasp)
    report["entry_warning"] = preview.residual_warning(motion, stamp, "12次元VSの接近",
        ("位置差", entry_error*1000, 25., "mm"))
    if np.linalg.norm(goal - pregrasp) > (.048 if whisk else .040):
        raise GraspNotConverged("12次元VSの予測が最終補正の範囲外です")
    preview.prediction(job, ("right", "left")[hand], [goal], stamp, reference_frame=first + (
        len(path) if indices is None else len(indices)) - 1)
    for tick in range(MAX_UPDATES + 1):
        actual = solver.forward(measured)[hand, :3, 3]
        command = np.asarray(motion.last_receipt["command"], float)
        sent = solver.forward(command)[hand, :3, 3]
        error = float(np.linalg.norm(goal - actual))
        if whisk:
            whisk_entry.check(solver, measured, frame)
        history = report["updates"]
        history.append(dict(observed_ns=stamp, measured_xyz_m=actual.tolist(), command_xyz_m=sent.tolist(),
                            height_m=frame.height(actual), error_m=error))
        write(output, report)
        stalled = tick >= 5 and np.linalg.norm(actual-history[-6]["measured_xyz_m"]) < .0005
        low = frame.minimum is not None and frame.height(actual) < frame.minimum
        if error <= .002 or low or stalled or tick == MAX_UPDATES or report["entry_warning"]:
            break
        # Integrate around the last command, with a bounded measured tracking bias.
        desired = frame.project(goal + cap(sent-actual, .020), .0004)
        target = sent + cap(.65 * (desired-sent), STEP)
        trial = solve_step(solver, hand, command, first_command[:3, :3], target, frame)
        if np.linalg.norm(solver.forward(trial)[hand, :3, 3] - first_command[:3, 3]) > .048:
            # Never send an out-of-bounds correction. Check stillness at the last safe command.
            report["travel_limited"] = True
            break
        if whisk:
            # Screen both the sent posture and the measured tracking bias.
            whisk_entry.check(solver, trial, frame)
            whisk_entry.check(solver, measured + trial - command, frame)
        motion.segment(name + "_vs12", np.stack((command, trial)), np.array([0., PERIOD]))
        measured, stamp = feedback(motion, config, solver, hand, frame, max(stamp, motion.last_receipt["sent_ns"]), goal=goal)

    measured, stamp = feedback(motion, config, solver, hand, frame, stamp, settle=True, goal=goal)
    final = solver.forward(measured)[hand, :3, 3]
    final_error = float(np.linalg.norm(final-goal))
    if whisk:
        whisk_entry.check(solver, measured, frame)
    from .taught_replay import warn_grip_height
    warn_grip_height(job, name, frame.height(final), frame.minimum, stamp)
    warning = preview.residual_warning(motion, stamp, "12次元VSの把持",
        ("位置差", final_error*1000, TOLERANCE*1000, "mm"))
    report.update(converged=True, stationary=True, observed_ns=stamp, measured_xyz_m=final.tolist(),
                  position_error_m=final_error, position_tolerance_m=TOLERANCE, warning=warning)
    write(output, report)
    return report, measured, stamp
