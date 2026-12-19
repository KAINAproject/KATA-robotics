"""Approach one utensil, returning the final motion receipt with the fingers held."""
from time import monotonic_ns

import numpy as np
from policies.reference_replay.pinocchio_ik import TablePinocchioIK

from kata.detection import ObservationUnavailable
from kata.modules import profile_path, read, step_dir, write
from kata.motion_client import RemoteMotion
from kata.pickup import approach_orientation, pickup_model
from . import preview
from .grasp_path import final_position_goal, settled_grasp_command, solve_grasp_goal


def approach(job, name, policy, stop, *, check_only=False):
    config, model = pickup_model(read(profile_path(job)), name, mode=job["mode"])
    if not check_only:
        write(step_dir(job) / "pickup-model.json", model)
    target = model["target"]
    policy.prepare_grasp(config, target)
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    options = {"check_only": True} if check_only else {}
    shot = job.ask("observe-pickup-depth", pickup=name, **options)
    if shot["pickup"] != name or shot["run_id"] != job["run_id"]:
        raise ObservationUnavailable("接近対象とD435の観測が一致しません")
    orientation = approach_orientation(model, shot["xyz_m"])
    motion = RemoteMotion(job, stop)
    previous = job.get("inputs", {}).get("last_motion_receipt") or {}
    if not check_only:
        opened = job.ask("open-motion", **({"seed": shot["seed"]} if job["mode"] == "recorded" else {}))
        current = np.array(previous["command"]) if "command" in previous else motion.feedback()
    after = shot["monotonic_ns"]
    live = job["mode"] == "live"
    key = "bowl" if target == "right-cup" else target
    motion.check()
    obs = job.ask("observe-pickup-wrist", pickup=name, after_ns=after, depth_ns=shot["monotonic_ns"], **options)
    if (obs["pickup"] != name or obs["observed_ns"] <= after or obs["stamps"][-1] != obs["observed_ns"]):
        raise ObservationUnavailable("今回の接近に対応する新しい手首画像がありません")
    obs[key] = shot
    palms = np.stack([solver.forward(np.asarray(q))[0] for q in obs["joints"]])
    point = policy.predict_grasp(config, target, obs, palms)
    goal = final_position_goal(palms[-1], point, orientation)
    if check_only:
        current = np.array(shot["seed"] if job["mode"] == "recorded" else obs["joints"][-1])
    command = solve_grasp_goal(solver, current, current, 0, goal, None)
    after = obs["observed_ns"]
    if live and not 0 <= monotonic_ns()-after <= model["max_prediction_age_ms"]*1_000_000:
        raise ObservationUnavailable("接近指令の計算中に手首観測の有効時間を超えました")
    if check_only:
        return dict(command=command.tolist(), start=current.tolist(), duration=model["command_duration_s"],
                    goal_xyz_m=goal[:3, 3].tolist(), observed_ns=after)
    preview.mask_inputs(job, "right", name, obs["masks"])
    preview.prediction(job, "right", [palms[-1, :3, 3], goal[:3, 3]], after)
    tolerance = model["tracking_tolerance_m"]
    segment = motion.begin_waypoint("approach-" + name, current, command, model["command_duration_s"],
                                    ik_target=("right", goal[:3, 3]), tracking_tolerance_m=tolerance)
    receipt = motion.waypoint_receipt(segment)
    motion.last_receipt = receipt
    settled = settled_grasp_command(motion, solver, 0, receipt["sent_ns"], config, goal[:3, 3], tolerance)
    if settled is None:
        raise ObservationUnavailable("接近指令後の新しい実測で掌の静止を確認できませんでした")
    boundary = dict(command=receipt["command"], sent_ns=receipt["sent_ns"])
    if "frame" in previous:
        boundary["frame"] = previous["frame"]
    write(step_dir(job) / "boundary.json", boundary)
    return dict(service="trajectory/wrist-dp", operation=job["operation"], checkpoint_sha256=model["checkpoint_sha256"],
                target=name, predictions=1, observed_ns=after, sent_ns=receipt["sent_ns"],
                goal_xyz_m=goal[:3, 3].tolist(), termination=settled,
                outputs=dict(io=opened, last_motion=job["step"], last_motion_receipt=boundary))
