"""Build reference plans with Pinocchio and replay the taught joint segments."""
from dataclasses import asdict, replace
from hashlib import sha256
import time

import numpy as np

from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.reference_replay import cupmovev3
from policies.reference_replay.pick_place_hybrid import load_reference, plan, timing
from policies.reference_replay.pick_place_phases import FINGER_JOINTS, SIDES
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.reference_replay.planner import load_config
from policies.reference_replay.segments import smoothstep
from tools.pointcloud_reference_baseline import sha
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF

from kata import taught
from kata.grasp_geometry import grasp_windows
from kata.motion_diagnosis import axis_index, destination, movement
from kata.modules import run_dir
from uuid import UUID
import json
from . import taught_replay
from .cup_fingers import move_thumb, prepare_grasp_fingers, wait_for_thumb
from kata.commands import home_speed, joints_stationary
from kata.detection import ObservationUnavailable
from . import preview
from .kettle_return import fresh_feedback, settle_settings
from kata.modules import MODE, profile_path, read, serve, step_dir, watching, write
from kata.motion_client import RemoteMotion
from .artifacts import boundary_result, load_approach, read_arrays, save_arrays


def scene(job, key, coordinate_frame):
    record = job["inputs"][key]
    if record["coordinate_frame"] != coordinate_frame:
        raise ValueError("Observation and trajectory coordinate frames differ")
    return record, {k:np.array(v) for k,v in record["anchors"].items()}


def prepare(job, config, reference):
    record, anchors = scene(job, "initial", config["ee_frame"])
    output = step_dir(job) / "plan"
    source = {"kind":"live" if MODE == "live" else "bundled_smoke"}
    report = plan(config, reference, record["frame"], output, source, detection=(anchors, record["quality"]))
    with np.load(output / "trajectory.npz", allow_pickle=False) as data:
        digests = {k:sha256(data[k].tobytes()).hexdigest() for k in data.files}
    return dict(frames=report["frames"], array_sha256=digests, outputs={"plan":job["step"]})


def load_plan(job, config):
    root = step_dir(job, "plan") / "plan"
    report = read(root / "plan.json")
    source = "live" if MODE == "live" else "bundled_smoke"
    if (report["status"] != "ready" or report["source"]["kind"] != source
            or report["command_names"] != list(KAINA_COMMAND_NAMES) or report["ee_frame"] != config["ee_frame"]
            or report["schema"] != "kaina-table-reference-plan-v1"):
        raise ValueError("Plan identity or source differs from execution")
    for path, key in ((root / "trajectory.npz","trajectory_sha256"), (V4_URDF,"urdf_sha256"),
                      (MODEL_SOURCE,"joint_contract_sha256")):
        if sha(path) != report[key]:
            raise ValueError(f"Execution input changed: {path}")
    with np.load(root / "trajectory.npz", allow_pickle=False) as data:
        return report, data["commands"], data["time_s"], data["ee_root_poses"]


def home_target(job, config, commands, phase, frame):
    if type(frame) != int or not 0 <= frame < len(commands):
        raise ValueError("Initial frame is outside the reference")
    if phase == "manual" and frame == 0 and config.get("idle_fingers"):
        # Manual home receives the base recording, before the idle pose is applied.
        target = commands[0].copy()
        for rule in config["idle_fingers"]:
            if rule["first"] == 0:
                joints, angles = taught.idle_pose(KAINA_COMMAND_NAMES, rule["side"], commands[0])
                target[joints] = angles
        return target
    if phase == "manual" and frame and config["schema"] == taught.SCHEMA:
        commands = taught_replay.caddy_thumb_mpf(commands, config)
        if job["mode"] == "live":
            commands = taught_replay.live_thumb_commands(commands, config, grasp_windows(config, taught.ROOT))
        if config.get("recorded_sections") or config.get("chasen_placement", {}).get("reference"):
            recording = dict(taught.asset(config, "trajectory.npz"), commands=commands)
            commands = taught.with_recorded_sections(config, recording)["commands"]
    target = commands[frame]
    if phase in ("start", "manual"):
        for source in config.get("recorded_sections", []):
            if source.get("caddy_pick") and frame == source["frame_pairs"][0][0]:
                if preopen := taught_replay.caddy_open_thumb(source):
                    joints, angles = preopen
                    target = target.copy()
                    target[joints] = angles
    return target


def home_path(settings, phase, current, target):
    distance = float(np.max(np.abs(target-current)))
    speed = home_speed(settings)
    duration = settings["home_min_seconds"]
    if speed is not None:
        duration = max(duration, 1.875 * distance / speed)
    settle = phase == "return" or settings["wait_for_manual_home_settle" if phase == "manual" else "wait_for_home_settle"]
    period = 1 / settings["command_hz"]
    if phase == "start" and not settle and distance < settings["home_tolerance_rad"] and (speed is None or distance <= speed*period):
        return target[None], np.array([0.]), settle
    else:
        times = np.linspace(0., duration, int(np.ceil(duration / period)) + 1)
        t = times / duration
        weight = t**3 * (10 + t*(-15 + 6*t))
        return current + weight[:,None]*(target-current), times, settle


def return_stationary(samples, stamp, measured, target, settings):
    """The target is used only by the caller to report the residual."""
    return joints_stationary(samples, stamp, measured, seconds=settings["settle_seconds"],
                             spread_rad=settings.get("return_stationary_spread_rad", .01),
                             hz=settings["command_hz"])


def wait_for_joints(motion, settings, target, label, *, seconds, indices=slice(None)):
    """A command receipt marks the start of a new measured window, including short moves."""
    window = dict(settings, settle_seconds=seconds)
    feedback = settle_settings(motion, settings)
    feedback["settle_seconds"] = settings.get("home_settle_timeout_seconds") or seconds + 1.
    samples = []
    for measured, stamp in fresh_feedback(motion, feedback):
        if return_stationary(samples, stamp, measured[indices], target[indices], window):
            motion.check()
            error = float(np.max(np.abs(measured[indices]-target[indices])))
            warning = preview.residual_warning(motion, stamp, label,
                ("最大関節誤差", error, settings["home_tolerance_rad"], "rad"))
            return measured, dict(reason="stationary", dwell_ns=stamp-samples[0][0], observed_ns=stamp,
                                  max_error_rad=error, warning=warning)
    raise ObservationUnavailable(f"{label}への移動後に関節実測の静止を確認できませんでした")


def home(job, config, commands, stop):
    phase = job["args"].get("phase", "manual")
    frame = job["args"].get("first_frame", 0)
    settings = config["execution"]
    if phase != "manual":
        loader = taught_replay.load if config["schema"] == taught.SCHEMA else load_plan
        report, commands, _, _ = loader(job, config)
        if phase == "start" and not 0 <= (time.time_ns() - int(report["planned_at_ns"])) / 1e9 <= settings["max_plan_age_seconds"]:
            raise ValueError("初期計画の有効時間を超えました")
    target = home_target(job, config, commands, phase, frame)
    opened = job.ask("open-motion", seed=target.tolist())
    motion = RemoteMotion(job, stop)
    current = motion.feedback()
    if phase in ("return", "section"):
        current = np.array(job["inputs"]["last_motion_receipt"]["command"])
    rows, times, settle = home_path(settings, phase, current, target)
    motion.segment("home-" + phase, rows, times)
    if settle or job["mode"] == "live":
        _, result = wait_for_joints(motion, settings, target, "初期姿勢",
                                    seconds=settings["settle_seconds"] if settle else .3)
        write(step_dir(job) / f"{phase}-settle.json", result)
    write(step_dir(job) / "io.json", opened)
    outputs = {"io":opened}
    if config["schema"] == taught.SCHEMA:
        outputs["last_motion_receipt"] = dict(frame=frame, sent_ns=motion.last_receipt["sent_ns"],
                                              command=motion.last_receipt["command"])
    return dict(phase=phase, joints=len(target), outputs=outputs)



def open_thumb_for_grasp(commands, side, pick, place, angle, begin, end, transition, *, ik_only):
    if not np.isfinite(angle) or abs(angle) > 3.14:
        raise ValueError("Invalid live cup thumb MPA angle")
    joint = KAINA_COMMAND_NAMES.index(side + "_thumb_mpa")
    result = commands.copy()
    if not ik_only:
        # The correction holds the handoff fingers and carry blends into the taught grasp.
        result[begin:pick.commit, joint] = angle
        return result

    opened = begin if side == "left" else pick.handoff
    start = max(begin, opened - transition)
    finish = min(end, place.commit + transition)
    frames = np.arange(start, finish + 1)
    distance = np.maximum(opened - frames, frames - place.commit)
    weight = smoothstep(np.clip(1 - distance / transition, 0., 1.))
    result[frames, joint] = commands[frames, joint] + weight * (angle - commands[frames, joint])
    result[opened:place.commit+1, joint] = angle
    return result


def wait_for_palm(motion, config, solver, hand, goal, tolerance):
    from kata.grasp_geometry import GraspConvergence
    rules = dict(prediction_translation_m=.005, settled_radius_m=tolerance, settled_spread_m=.005, settled_seconds=.3)
    gate = GraspConvergence(rules, goal, config["execution"]["command_hz"])
    for q, stamp in fresh_feedback(motion, settle_settings(motion, config["execution"])):
        pose = solver.forward(q)[hand]
        check = gate.update(stamp, pose[:3, 3], rotation=pose[:3, :3])
        if check["converged"]:
            preview.residual_warning(motion, stamp, "茶碗への接近", ("位置差", check["distance_m"]*1000, tolerance*1000, "mm"))
            return
    raise ObservationUnavailable("茶碗への接近後に掌の静止を確認できませんでした")


def approach(job, config, reference, stop):
    report, commands, times, nominal = load_plan(job, config)
    side = job["args"]["side"]
    hand = SIDES.index(side)
    pick, place = reference.phases[2 * hand:2 * hand + 2]
    refresh = report["cup_handover_refresh_frame"]
    begin, end = (0, report["kettle_reference_frames"][0] - 1) if side == "right" else (refresh, len(commands) - 1)
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    if side == "left":
        observed, anchors = scene(job, "handover", config["ee_frame"])
        prior = job["inputs"]["boundary_receipt"]
        if prior["frame"] != refresh or observed["frame"]["monotonic_ns"] <= prior["sent_ns"]:
            raise ValueError("Handover observation predates the boundary command")
        current = {key: np.array(value["current"]) for key, value in report["anchors"].items()}
        cup = anchors["handover_cup"]
        if MODE == "live" or not np.array_equal(cup, current["handover_cup"]):
            commands, nominal, _ = cupmovev3.update_left(solver, reference, commands, nominal, current, refresh, cup)
            times = timing(config, commands)

    motion = RemoteMotion.for_skill(job, stop)
    ik_only = job["args"].get("ik_only", False)
    angle = job["args"].get("live_thumb_mpa_rad")
    if angle is None and not ik_only:
        angle = config.get("cup_pick", {}).get("thumb_open_mpa_rad", {}).get(side)
    if MODE == "live" and angle is not None:
        transition = config["cup_pick"]["entry_blend_frames"]
        start = commands[begin]
        commands = open_thumb_for_grasp(commands, side, pick, place, angle, begin, end, transition, ik_only=ik_only)
        times = timing(config, commands)
        if side == "left" and not np.array_equal(start, prior["command"]):
            raise ValueError("Left approach does not start from the handover command")
        if side == "left" or not ik_only:
            thumb = [KAINA_COMMAND_NAMES.index(side + "_thumb_mpa")]
            move_thumb(motion, config, side + "_thumb_open", start, thumb, commands[begin, thumb], transition)
            settings = config["execution"]
            hand_label = "左" if side == "left" else "右"
            wait_for_thumb(motion, settings, thumb, commands[begin, thumb], settings["home_tolerance_rad"],
                           f"{hand_label}親指の開き")

    if ik_only:
        pick = replace(pick, handoff=pick.commit)
        motion.segment(side + "_approach", commands[begin:pick.commit+1], times[begin:pick.commit+1],
                       first_frame=begin)
        if MODE == "live":
            wait_for_palm(motion, config, solver, hand, nominal[pick.commit, hand, :3, 3],
                          config["refinement"]["grasp_position_tolerance_m"])
    elif MODE == "live":
        goal = nominal[pick.commit, hand, :3, 3]
        distance = config["refinement"]["pick_handoff_distance_m"]

        # The entry radius selects where to switch policies, never when to close.
        def in_pick_region():
            return np.linalg.norm(solver.forward(motion.feedback())[hand, :3, 3] - goal) <= distance

        last = pick.commit - 1
        reached = motion.segment(side + "_approach", commands[begin:last+1], times[begin:last+1],
                                 until=in_pick_region, first_frame=begin)
        wait_for_palm(motion, config, solver, hand, goal, distance)
        at, q = reached if reached is not None else (times[last], motion.last_command)
        handoff = int(np.searchsorted(times, at + 1e-9, side="right") - 1)
        times[handoff], commands[handoff] = at, q
        pick = replace(pick, handoff=handoff)
    else:
        motion.segment(side + "_approach", commands[begin:pick.handoff+1], times[begin:pick.handoff+1], first_frame=begin)

    dest = step_dir(job)
    checksum = save_arrays(dest / "approach.npz", commands=commands, times=times, nominal=nominal,
                           taught_joints=reference.joints)
    write(dest / "handoff.json", dict(pick=asdict(pick), rejoin_by=place.handoff, end=end,
                                      plan_step=job["inputs"]["plan"], sha256=checksum,
                                      urdf_sha256=report["urdf_sha256"],
                                      joint_contract_sha256=report["joint_contract_sha256"]))
    return boundary_result(job, motion, begin, pick.handoff, "approach")


def carry(job, config, stop):
    handoff, arrays = load_approach(job)
    side = job["args"]["side"]
    pick = handoff["pick"]
    commit, end = pick["commit"], handoff["end"]
    commands, times = arrays["commands"], arrays["times"]
    ik_only = job["args"].get("ik_only", False)
    if ik_only:
        receipt = job["inputs"]["approach_receipt"]
        if pick["handoff"] != commit:
            raise ValueError("IK approach did not reach the grasp commit frame")
    else:
        dest = step_dir(job, "correction")
        correction = read(dest / "correction.json")
        if correction["approach_step"] != job["inputs"]["approach"] or correction["side"] != side:
            raise ValueError("Grasp correction belongs to a different approach")
        patch = read_arrays(dest / "correction.npz", correction["sha256"])["commands"]
        if (patch.ndim != 2 or patch.shape[1] != commands.shape[1]
                or not 1 <= len(patch) <= handoff["rejoin_by"] - commit):
            raise ValueError("Invalid grasp rejoin segment")
        commands[commit:commit+len(patch)] = patch
        receipt = job["inputs"]["correction_receipt"]
        if MODE == "live" and "cup_pick" not in config and not np.array_equal(commands[commit], receipt["command"]):
            # Legacy wrist patches stored taught fingers while sending the approach handoff fingers.
            commands[commit, FINGER_JOINTS] = commands[pick["handoff"], FINGER_JOINTS]
    if receipt["frame"] != commit or not np.array_equal(commands[commit], receipt["command"]):
        origin = "last approach command" if ik_only else "last wrist command"
        raise ValueError(f"Carry trajectory does not start at the {origin}")
    motion = RemoteMotion.for_skill(job, stop)
    motion.last_receipt = receipt
    if MODE == "live" and not ik_only:
        hold_until = pick["hold_until"]
        prepare_grasp_fingers(motion, config, side, commands, commit, hold_until, FINGER_JOINTS,
                              thumb_first=config.get("cup_pick", {}).get("thumb_mpf_first"))
        times = timing(config, commands)
    motion.segment(side + "_carry_place", commands[commit:end+1], times[commit:end+1], first_frame=commit)
    if side == "left" and MODE == "live":
        wait_for_joints(motion, config["execution"], commands[end], "茶碗返却後の姿勢",
                        seconds=config["execution"]["settle_seconds"])
    return boundary_result(job, motion, commit, end, "last_motion")


def replay_reference(job, config, stop):
    if job["args"]["segment"] != "kettle":
        raise ValueError("Unknown reference segment")
    report, commands, times, _ = load_plan(job, config)
    begin, end = report["kettle_reference_frames"][0] - 1, report["cup_handover_refresh_frame"]
    motion = RemoteMotion.for_skill(job, stop)
    motion.segment("kettle_reference", commands[begin:end+1], times[begin:end+1], first_frame=begin)
    return boundary_result(job, motion, begin, end, "boundary")


def correction_seed(job):
    if job["mode"] == "recorded":
        source = run_dir(job).parent / str(UUID(job["args"]["source_run"]))
        last = None
        with (source/"robot-io.jsonl").open() as log:
            for line in log:
                last = line
        if last is None:
            raise ValueError("修正元の関節実測がありません")
        return json.loads(last)["measured"]
    return [0.] * 38  # The live controller supplies the actual starting pose.


def correction_goal(args, config, current):
    side, move = args["side"], args["move"]
    index, delta = axis_index(side,move)
    goal = np.asarray(destination(current,side,move))
    solver = TablePinocchioIK(np.eye(4))
    at,count,_,sign = solver.joints[index]
    if count == 1 and not solver.model.lowerPositionLimit[at] <= goal[index]*sign <= solver.model.upperPositionLimit[at]:
        raise ValueError("修正先がロボットモデルの関節可動域を外れます")
    limit = config["execution"].get("max_speed_rad_s")
    duration = max(.6, abs(np.radians(delta))/limit) if limit else .6
    return goal, duration, index, delta


def correct_motion(job, config, stop):
    args = job["args"]
    job.ask("open-motion", seed=correction_seed(job))
    motion = RemoteMotion(job, stop)
    current, before_ns = motion.feedback_sample()
    side, move = args["side"], args["move"]
    goal, duration, index, delta = correction_goal(args, config, current)
    motion.segment("motion_correction",np.stack([current,goal]),[0.,duration])
    after, check = wait_for_joints(motion, config["execution"], goal, "手動補正", seconds=.3, indices=[index])
    after_ns = check["observed_ns"]
    return dict(side=side, move=move, label=movement(side,move), joint=KAINA_COMMAND_NAMES[index], commanded_delta_deg=delta,
                measured_delta_deg=round(float(np.degrees(after[index]-current[index])),2),
                before_ns=before_ns,after_ns=after_ns,outputs={})


class ReferenceIK:
    name = "trajectory/reference-ik"

    def handle(self, operation, job):
        if operation == "preview-kettle-trajectory":
            from .kettle_editor import preview
            return preview(job["config"], job["draft"])
        with watching(job) as stop:
            path = profile_path(job)
            config = read(path)
            if operation == "check-motion-plan":
                from .preflight import check
                return check(job, config, stop)
            if job["mode"] == "live" and config.get("schema") == taught.SCHEMA:
                config = taught_replay.ik_for_phase(config, preflight=False)
            if operation == "correct-motion":
                return dict(correct_motion(job, config, stop), service=self.name, operation=operation)
            if config.get("schema") == taught.SCHEMA:
                if operation == "clear-startup-view":
                    from .startup_search import clear_startup_view
                    result = clear_startup_view(job, config, stop)
                elif operation == "prepare-taught":
                    result = taught_replay.prepare(job, config)
                elif operation == "replay-taught":
                    result = taught_replay.replay(job, config, stop)
                elif operation == "home":
                    result = home(job, config, taught.base_trajectory(config)["commands"], stop)
                else:
                    raise ValueError("Unsupported skill for a taught reference")
                return dict(result, service=self.name, operation=operation)
            config = load_config(path)
            if operation == "plan":
                result = prepare(job, config, load_reference(config))
            elif operation == "home":
                result = home(job, config, load_reference(config).joints, stop)
            elif operation == "approach":
                result = approach(job, config, load_reference(config), stop)
            elif operation == "carry":
                result = carry(job, config, stop)
            elif operation == "reference":
                result = replay_reference(job, config, stop)
            else:
                raise ValueError("Unknown reference IK operation")
            return dict(result, service=self.name, operation=operation)


if __name__ == "__main__":
    serve(ReferenceIK())
