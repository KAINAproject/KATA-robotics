"""Reference warping, IK and per-skill motion planning. Only robot-io publishes targets."""
from dataclasses import replace
from hashlib import sha256
import json
import time

import numpy as np
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.reference_replay import cupmovev3
from .commands import home_speed
from policies.reference_replay.pick_place_hybrid import load_reference, plan, timing
from policies.reference_replay.pick_place_phases import FINGER_JOINTS, SIDES
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.reference_replay.planner import load_config
from policies.reference_replay.visual_servo_dp import play_pick
from tools.pointcloud_reference_baseline import sha, smoothstep
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF

from .modules import MODE, call, profile_path, read, run_dir, serve, step_dir, watching, write
from .motion_client import RemoteMotion, RemoteWrist


def scene(job, key):
    record = read(step_dir(job, key) / "scene.json")
    return record, {k:np.array(v) for k,v in record["anchors"].items()}


def prepare(job, config, reference):
    record, anchors = scene(job, "initial")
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


def home(job, config, reference, stop):
    phase = job["args"].get("phase", "manual")
    settings = config["execution"]
    target = reference.joints[0]
    if phase != "manual":
        report, commands, _, _ = load_plan(job, config)
        target = commands[0]
        if phase == "start" and not 0 <= (time.time_ns() - int(report["planned_at_ns"])) / 1e9 <= settings["max_plan_age_seconds"]:
            raise ValueError("初期計画の有効時間を超えました")
    opened = call("robot-io", "open", dict(job, seed=target.tolist()), timeout=settings["connect_timeout_seconds"] + 5)
    motion = RemoteMotion(job, opened["token"], stop)
    current = motion.feedback()
    if phase == "return":
        current = np.array(read(step_dir(job, "last_motion") / "boundary.json")["command"])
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
    return dict(phase=phase, joints=len(target), outputs={"io":job["step"]})


def recorded_prediction(job, client):
    side = job["args"]["side"]
    case = call("perception", "recorded-wrist", job)
    response = call("wrist-dp", "infer", dict(observation=case["observation"], context={"side":side}))
    action, _ = client.result(side, response)
    if action is None:
        raise ValueError("録画のカップが未検出です")
    delta = action - np.asarray(case["expected"])
    mm = float(1000 * np.linalg.norm(delta[:3]))
    deg = float(np.rad2deg(np.linalg.norm(delta[3:])))
    if not np.isfinite(delta).all() or mm > .01 or deg > .01:
        raise ValueError("録画の期待値と手首DPの出力が一致しません")
    return dict(side=side, position_difference_mm=mm, rotation_difference_deg=deg)


def live_cup(job, config, reference, client, motion, stop, commands, times, nominal, begin, end):
    side = job["args"]["side"]
    hand = SIDES.index(side)
    pick, place = reference.phases[2*hand:2*hand+2]
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    goal = nominal[pick.commit,hand,:3,3]
    distance = config["refinement"]["pick_handoff_distance_m"]
    def close_to_cup():
        return np.linalg.norm(solver.forward(motion.feedback())[hand,:3,3] - goal) <= distance
    last = pick.commit - 1
    boundary = motion.segment(side + "_approach", commands[begin:last+1], times[begin:last+1], until=close_to_cup)
    if boundary is None:
        while not close_to_cup():
            motion.check()
            stop.wait(1 / config["execution"]["command_hz"])
        boundary = times[last], commands[last]
    at, q = boundary
    handoff = int(np.searchsorted(times, at+1e-9, side="right") - 1)
    times, commands = times.copy(), commands.copy()
    times[handoff], commands[handoff] = at, q
    pick = replace(pick, handoff=handoff)
    fingers = q[FINGER_JOINTS].copy()
    motion.fingers = fingers
    try:
        with (step_dir(job) / "wrist_refinement.jsonl").open("x", buffering=1) as log:
            def record(entry):
                log.write(json.dumps(entry, allow_nan=False) + "\n")
            commands, _ = play_pick(config, solver, reference, client, pick, commands, nominal, times,
                                    motion, motion, stop, record, place.handoff, update_from=handoff)
    finally:
        motion.fingers = None
    count = pick.hold_until - pick.commit
    weight = smoothstep(np.arange(count)/count)[:,None]
    rows = slice(pick.commit,pick.hold_until)
    commands[rows, FINGER_JOINTS] = (1-weight)*fingers + weight*commands[rows,FINGER_JOINTS]
    times = timing(config, commands)
    motion.segment(side + "_carry_place", commands[pick.commit:end+1], times[pick.commit:end+1],
                   settle=config["execution"]["settle_seconds"] if side == "left" else 0.)


def replay(job, config, reference, stop):
    report, commands, times, nominal = load_plan(job, config)
    kettle = report["kettle_reference_frames"]
    refresh = report["cup_handover_refresh_frame"]
    motion = RemoteMotion(job, read(step_dir(job, "io") / "io.json")["token"], stop)
    result = {}
    key = "last_motion"
    if job["operation"] == "reference":
        if job["args"]["segment"] != "kettle":
            raise ValueError("Unknown reference segment")
        begin, end = kettle[0]-1, refresh
        motion.segment("kettle_reference", commands[begin:end+1], times[begin:end+1])
        key = "boundary"
    else:
        side = job["args"]["side"]
        if side not in SIDES:
            raise ValueError("Unknown hand")
        begin, end = (0, kettle[0]-1) if side == "right" else (refresh, len(commands)-1)
        if side == "left":
            observed, anchors = scene(job, "handover")
            prior = read(step_dir(job, "boundary") / "boundary.json")
            if observed["frame"]["monotonic_ns"] <= prior["sent_ns"]:
                raise ValueError("Handover observation predates the boundary command")
            current = {k:np.array(v["current"]) for k,v in report["anchors"].items()}
            cup = anchors["handover_cup"]
            if MODE == "live" or not np.array_equal(cup, current["handover_cup"]):
                solver = TablePinocchioIK(np.eye(4), config["ik"])
                commands, nominal, _ = cupmovev3.update_left(solver, reference, commands, nominal, current, refresh, cup)
                times = timing(config, commands)
        client = RemoteWrist(job, config)
        if MODE == "recorded":
            result["recorded_prediction"] = recorded_prediction(job, client)
            motion.segment(side + "_cup_replay", commands[begin:end+1], times[begin:end+1],
                           settle=config["execution"]["settle_seconds"] if side == "left" else 0.)
        else:
            live_cup(job, config, reference, client, motion, stop, commands, times, nominal, begin, end)
    receipt = motion.last_receipt
    write(step_dir(job) / "boundary.json", dict(frame=end, sent_ns=receipt["sent_ns"], command=receipt["command"]))
    return dict(result, first_frame=begin, last_frame=end, sent_ns=receipt["sent_ns"], outputs={key:job["step"]})


def abort_motion(job):
    (run_dir(job) / "cancelled").touch()
    try:
        call("robot-io", "cancel", job, timeout=1)
    except RuntimeError:
        pass


class Trajectory:
    name = "trajectory"

    def handle(self, route, job):
        if route != "skill":
            raise ValueError("Unknown trajectory route")
        with watching(job, on_failure=lambda: abort_motion(job)) as stop:
            config = load_config(profile_path(job))
            reference = load_reference(config)
            step_dir(job).mkdir(exist_ok=True)
            operation = job["operation"]
            if operation == "plan":
                result = prepare(job, config, reference)
            elif operation == "home":
                result = home(job, config, reference, stop)
            elif operation in {"anchored", "reference"}:
                result = replay(job, config, reference, stop)
            else:
                raise ValueError("Unknown trajectory operation")
            return dict(result, service=self.name, operation=operation)


if __name__ == "__main__":
    serve(Trajectory())
