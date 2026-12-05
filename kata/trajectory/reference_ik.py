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
from . import taught_replay
from kata.commands import home_speed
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


def home(job, config, target, stop):
    phase = job["args"].get("phase", "manual")
    settings = config["execution"]
    if phase != "manual":
        loader = taught_replay.load if config["schema"] == taught.SCHEMA else load_plan
        report, commands, _, _ = loader(job, config)
        target = commands[0]
        if phase == "start" and not 0 <= (time.time_ns() - int(report["planned_at_ns"])) / 1e9 <= settings["max_plan_age_seconds"]:
            raise ValueError("初期計画の有効時間を超えました")
    opened = job.ask("open-motion", seed=target.tolist())
    motion = RemoteMotion(job, stop)
    current = motion.feedback()
    if phase == "return":
        current = np.array(job["inputs"]["last_motion_receipt"]["command"])
    distance = float(np.max(np.abs(target-current)))
    speed = home_speed(settings)
    duration = settings["home_min_seconds"]
    if speed is not None:
        duration = max(duration, 1.875 * distance / speed)
    settle = phase == "return" or settings["wait_for_manual_home_settle" if phase == "manual" else "wait_for_home_settle"]
    period = 1 / settings["command_hz"]
    if phase == "start" and not settle and distance < settings["home_tolerance_rad"] and (speed is None or distance <= speed*period):
        motion.segment("home-start", target[None], [0.])
    else:
        times = np.linspace(0., duration, int(np.ceil(duration / period)) + 1)
        t = times / duration
        weight = t**3 * (10 + t*(-15 + 6*t))
        motion.segment("home-" + phase, current + weight[:,None]*(target-current), times)
    if settle:
        start, reached = time.monotonic(), None
        while True:
            motion.check()
            now = time.monotonic()
            if np.max(np.abs(motion.feedback() - target)) < settings["home_tolerance_rad"]:
                reached = reached or now
                if now - reached >= settings["settle_seconds"]:
                    break
            else:
                reached = None
            limit = settings.get("home_settle_timeout_seconds")
            if limit is not None and now - start >= limit:
                raise RuntimeError("初期姿勢に収束しませんでした")
            stop.wait(period)
    write(step_dir(job) / "io.json", opened)
    outputs = {"io":opened}
    if config["schema"] == taught.SCHEMA:
        outputs["last_motion_receipt"] = dict(frame=0, sent_ns=motion.last_receipt["sent_ns"],
                                              command=motion.last_receipt["command"])
    return dict(phase=phase, joints=len(target), outputs=outputs)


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
    if MODE == "live":
        goal = nominal[pick.commit, hand, :3, 3]
        distance = config["refinement"]["pick_handoff_distance_m"]

        def close_to_cup():
            return np.linalg.norm(solver.forward(motion.feedback())[hand, :3, 3] - goal) <= distance

        last = pick.commit - 1
        reached = motion.segment(side + "_approach", commands[begin:last+1], times[begin:last+1], until=close_to_cup, first_frame=begin)
        if reached is None:
            while not close_to_cup():
                motion.check()
                stop.wait(1 / config["execution"]["command_hz"])
            reached = times[last], commands[last]
        at, q = reached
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
    dest = step_dir(job, "correction")
    correction = read(dest / "correction.json")
    if correction["approach_step"] != job["inputs"]["approach"] or correction["side"] != side:
        raise ValueError("Grasp correction belongs to a different approach")
    patch = read_arrays(dest / "correction.npz", correction["sha256"])["commands"]
    commands, times = arrays["commands"], arrays["times"]
    if (patch.ndim != 2 or patch.shape[1] != commands.shape[1]
            or not 1 <= len(patch) <= handoff["rejoin_by"] - commit):
        raise ValueError("Invalid grasp rejoin segment")
    commands[commit:commit+len(patch)] = patch
    if MODE == "live":
        fingers = commands[pick["handoff"], FINGER_JOINTS].copy()
        count = pick["hold_until"] - commit
        weight = smoothstep(np.arange(count) / count)[:, None]
        rows = slice(commit, pick["hold_until"])
        commands[rows, FINGER_JOINTS] = (1 - weight) * fingers + weight * commands[rows, FINGER_JOINTS]
        times = timing(config, commands)
    receipt = job["inputs"]["correction_receipt"]
    if receipt["frame"] != commit or not np.array_equal(commands[commit], receipt["command"]):
        raise ValueError("Carry trajectory does not start at the last wrist command")
    motion = RemoteMotion.for_skill(job, stop)
    motion.segment(side + "_carry_place", commands[commit:end+1], times[commit:end+1],
                   settle=config["execution"]["settle_seconds"] if side == "left" else 0., first_frame=commit)
    return boundary_result(job, motion, commit, end, "last_motion")


def replay_reference(job, config, stop):
    if job["args"]["segment"] != "kettle":
        raise ValueError("Unknown reference segment")
    report, commands, times, _ = load_plan(job, config)
    begin, end = report["kettle_reference_frames"][0] - 1, report["cup_handover_refresh_frame"]
    motion = RemoteMotion.for_skill(job, stop)
    motion.segment("kettle_reference", commands[begin:end+1], times[begin:end+1], first_frame=begin)
    return boundary_result(job, motion, begin, end, "boundary")


class ReferenceIK:
    name = "trajectory/reference-ik"

    def handle(self, operation, job):
        with watching(job) as stop:
            path = profile_path(job)
            config = read(path)
            if config.get("schema") == taught.SCHEMA:
                if operation == "prepare-taught":
                    result = taught_replay.prepare(job, config)
                elif operation == "replay-taught":
                    result = taught_replay.replay(job, config, stop)
                elif operation == "home":
                    initial = taught.asset(config, "trajectory.npz")["commands"][0]
                    result = home(job, config, initial, stop)
                else:
                    raise ValueError("Unsupported skill for a taught reference")
                return dict(result, service=self.name, operation=operation)
            config = load_config(path)
            if operation == "plan":
                result = prepare(job, config, load_reference(config))
            elif operation == "home":
                result = home(job, config, load_reference(config).joints[0], stop)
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
