"""Cup-grasp trajectory skill with synchronized observations and an in-process GPU policy."""
import json
from copy import deepcopy
from math import ceil, isfinite
from pathlib import Path
from time import monotonic, monotonic_ns, perf_counter

import numpy as np

from policies.reference_replay.cupmovev3_umi_contract import service_identity
from policies.reference_replay.pick_place_phases import FINGER_JOINTS, FPS, Phase
from policies.reference_replay.pinocchio_ik import ARM_INDICES, IKError, TablePinocchioIK
from policies.reference_replay.visual_servo_dp import (
    PalmStall, VisualServoClient, local_goal, rejoin_grasp, stall_lift_trajectory,
)
from policies.wrist_dp.cupmovev3_umi_servo import IMAGE_SIZE
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM, FINAL_GRASP_XYZ, anchor_grasp_io
from kata import taught
from kata.detection import ObservationUnavailable
from kata.grasp_geometry import FIXED_BOWL_SOURCES, GraspConvergence, next_grasp_waypoint
from kata.modules import MODE, profile_path, read, step_dir, watching, write
from kata.motion_client import RemoteMotion, abort_motion
from . import preview
from .artifacts import boundary_result, load_approach, save_arrays
from .grasp_path import settled_grasp_command, final_position_goal, first_unreached_waypoint, grasp_path_goals, grasp_waypoint, root_path, timed_grasp_commands


class RecordedGraspCheck(VisualServoClient):
    def __init__(self, job, config, bundle, infer):
        settings = config["refinement"]
        if Path(settings["checkpoint"]).name != bundle.name:
            raise ValueError("Wrist skill profile differs from the loaded checkpoint")
        self.job, self.bundle = job, bundle
        self.expected = service_identity(read(bundle / "refinement.json"))
        self.timeout = settings["timeout_seconds"]
        self.predict = infer

    def recorded_prediction(self, side):
        case = self.job.ask("observe-recorded-wrist", side=side, bundle=self.bundle.name)
        response = self.predict(case["observation"], {"side": side}, timeout=self.timeout)
        action, _ = self.result(side, response)
        for camera_side in ("left", "right"):
            masks = [row["cameras"][f"wrist_{camera_side}"]["mask_b64"] for row in case["observation"]["history"]]
            preview.mask_inputs(self.job, camera_side, f"{side}-cup UMI", masks, shape=(IMAGE_SIZE, IMAGE_SIZE), layers=2)
        if action is None:
            raise ValueError("録画のカップが未検出です")
        delta = action - np.asarray(case["expected"])
        mm = float(1000 * np.linalg.norm(delta[:3]))
        deg = float(np.rad2deg(np.linalg.norm(delta[3:])))
        if not np.isfinite(delta).all() or mm > .01 or deg > .01:
            raise ValueError("録画の期待値と手首DPの出力が一致しません")
        sample = case["observation"]["history"][-1]
        palm = np.asarray(sample["palms"])[("right", "left").index(side)]
        preview.prediction(self.job, side, [palm[:3, 3], local_goal(palm, action)[:3, 3]],
                           sample["monotonic_ns"], fixture=True)
        return dict(side=side, position_difference_mm=mm, rotation_difference_deg=deg)


def correct_live_grasp(job, config, policy, pick, data, rejoin_by, motion):
    name = pick.side + "-cup"
    hand = ("right", "left").index(pick.side)
    wrist = config["refinement"]
    cup = config["cup_pick"]
    replan_hz = cup.get("replan_hz")
    if replan_hz is not None and not 1 <= replan_hz <= FPS:
        raise ValueError("Cup correction replan rate must be within the prediction horizon")
    replan_period = 1. / replan_hz if replan_hz is not None else 0.
    selection = cup.get("waypoint_selection")
    one_update = selection in ("first", "first_unreached")
    spec = config["grasps"][name]
    bowl_position = spec.get("observation_pose") == BOWL_IN_PALM
    final_position = spec.get("action_target") == FINAL_GRASP_XYZ
    # Execute only the portion of a longer bowl forecast covered by the current update.
    horizon = spec.get("horizon", anchor_grasp_io(pick.side)["output_shape"][0])
    chunk_steps = min(horizon, max(1, round(FPS * replan_period))) if bowl_position else horizon
    timed_chunk = not final_position and selection == "first_unreached" and replan_period >= chunk_steps / FPS
    max_age_ns = spec.get("max_prediction_age_ms", config["cameras"]["max_age_ms"]) * 1_000_000
    replan_lead = cup.get("replan_lead_seconds", 0.)
    if not isfinite(replan_lead) or not 0 <= replan_lead < max_age_ns / 1e9:
        raise ValueError("Cup replan lead must be within the observation age limit")
    first_waypoint = max(0, ceil(FPS * replan_period) - 1)
    rules = cup["convergence"]
    tolerance = rules["prediction_translation_m"]
    prediction_only_waypoints = 1 if final_position else rules.get("prediction_only_waypoints")
    if prediction_only_waypoints is not None and (
            type(prediction_only_waypoints) is not int
            or not 1 <= prediction_only_waypoints <= config["grasps"][name]["horizon"]):
        raise ValueError("Invalid cup prediction window")
    control = dict(settled_seconds=.3, settled_spread_m=.005)
    control.update(rules)
    settled = GraspConvergence(control, None, replan_hz or wrist["update_hz"])
    commands, nominal = data["commands"], data["nominal"]
    current = motion.last_command
    after = motion.last_receipt["sent_ns"]
    fixed_bowl = None
    if spec.get("bowl_position_source") in FIXED_BOWL_SOURCES:
        region = "initial" if pick.side == "right" else "handover"
        fixed_bowl = job["inputs"][region].get("fixed_bowl")
        if (not fixed_bowl or fixed_bowl.get("source") != spec["bowl_position_source"]
                or fixed_bowl["run_id"] != job["run_id"] or fixed_bowl["side"] != pick.side):
            raise ObservationUnavailable("今回の把持に対応するD435の茶碗位置がありません")
        after = max(after, fixed_bowl["monotonic_ns"] + 125_000_000)
    motion.fingers = current[FINGER_JOINTS].copy()
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    entry = solver.forward(current)[hand]
    taught_pose = solver.forward(data["taught_joints"][pick.commit])[hand] if final_position else None
    recovery = wrist.get("stall_recovery")
    extension_m = cup.get("stall_goal_extension_m", 0.)
    if not isfinite(extension_m) or extension_m < 0 or (extension_m and recovery is None):
        raise ValueError("Invalid cup stall goal extension")
    stall = (PalmStall(recovery["watch_seconds"], recovery["movement_m"], wrist["grasp_position_tolerance_m"])
             if recovery is not None else None)
    lift_available = stall is not None
    extension_attempted = False
    position_tolerance = config["ik"]["position_tolerance_m"]
    policy.prepare_grasp(config, name)
    next_replan = monotonic()
    pending = None
    tick = 0
    attempt = 1
    max_attempts = config["detection_attempts"] if bowl_position else 1

    def retry_observation(age_ns):
        if attempt >= max_attempts:
            raise ObservationUnavailable("把持指令の計算中に手首観測の有効時間を超えました"
                                         f"（{age_ns/1e6:.0f} ms / 上限{max_age_ns/1e6:.0f} ms、{attempt}回）")
        return attempt + 1

    with (step_dir(job) / "wrist_refinement.jsonl").open("x", buffering=1) as log:
        while True:
            motion.stop.wait(max(0., next_replan - monotonic()))
            motion.check()
            if pending is not None and not one_update:
                after = max(after, monotonic_ns())
            observation_start = monotonic()
            observed = job.ask("observe-grasp-wrist", target=name, after_ns=after)
            if fixed_bowl is not None:
                observed["bowl"] = fixed_bowl
            stamp = observed["observed_ns"]
            if stamp <= after or stamp != observed["stamps"][-1]:
                raise ValueError("Grasp observation was already consumed")
            after = stamp
            received_age_ns = monotonic_ns() - stamp
            if bowl_position and received_age_ns > max_age_ns:
                log.write(json.dumps(dict(side=pick.side, image_monotonic_ns=stamp, observation_attempt=attempt,
                                          received_age_ms=received_age_ns / 1e6, expired_at="observation")) + "\n")
                attempt = retry_observation(received_age_ns)
                next_replan = monotonic()
                continue
            palms = np.stack([solver.forward(np.asarray(q))[hand] for q in observed["joints"]])
            palm = palms[-1]
            if tick == 0:
                entry_offset = entry @ np.linalg.inv(palm)
            next_replan = (observation_start if timed_chunk else monotonic()) + replan_period
            started = perf_counter()
            path = policy.predict_grasp(config, name, observed, palms)
            native_tick = tick * chunk_steps if timed_chunk else tick
            inference_ms = (perf_counter() - started) * 1000
            preview.mask_inputs(job, pick.side, name, observed.get("masks"))
            goals = final_position_goal(palm, path, taught_pose)[None] if final_position else root_path(palm, path)
            displacements = np.linalg.norm(path[:, :3], axis=1)
            path_extent = float(displacements.max())
            # Discard the candidate's convergence and stall history if it expires before dispatch.
            if max_attempts > 1:
                previous_state = deepcopy((settled, stall, extension_attempted))
            convergence_extent = float(displacements[:prediction_only_waypoints].max())
            check = settled.update(stamp, palm[:3, 3], path[0], path_extent_m=path_extent, rotation=palm[:3, :3])
            # End planning on a short prediction or a stalled palm. A separate
            # post-receipt window below is mandatory before the grasp.
            end_planning = check["converged"] or convergence_extent <= tolerance
            dwell_ns = check["dwell_ns"]
            command_pose = solver.forward(current)[hand] if not end_planning else None
            stalled = False
            if not end_planning and stall is not None:
                tracking_palm = command_pose[:3, 3]
                if pending is not None:
                    _, sent_ns, times, rows = pending
                    elapsed = np.clip((stamp - sent_ns) / 1e9, 0., times[-1])
                    i = min(np.searchsorted(times, elapsed, side="right") - 1, len(times) - 2)
                    weight = (elapsed - times[i]) / (times[i+1] - times[i])
                    sent = rows[i] + weight * (rows[i+1] - rows[i])
                    tracking_palm = solver.forward(sent)[hand, :3, 3]
                stalled = stall.observe(palm[:3, 3], tracking_palm, monotonic())
            if not stalled:
                extension_attempted = False
            waypoint = 0
            if not final_position and selection != "first" and not end_planning and (timed_chunk or path_extent > tolerance):
                blended_goals = grasp_path_goals(palm, path[:chunk_steps], cup=cup, entry_offset=entry_offset,
                                                 tick=native_tick, advance=timed_chunk)
                if selection == "first_unreached":
                    waypoint = first_unreached_waypoint(blended_goals, palm, command_pose, config["ik"])
                else:
                    candidate = next_grasp_waypoint(blended_goals[first_waypoint:, :3, 3],
                                                    command_pose[:3, 3], position_tolerance)
                    waypoint = None if candidate is None else first_waypoint + candidate
            frame = min(pick.handoff + native_tick, pick.commit)
            reference = commands[min(frame + 1, pick.commit)]
            command = None
            applied_extension = 0.
            if (stalled and not extension_attempted and extension_m and observed["target_visible"]
                    and path_extent > tolerance):
                candidate = first_waypoint if waypoint is None else waypoint
                if displacements[candidate] > position_tolerance:
                    # Extend a fresh copy of the DP target. Only the original path decides convergence.
                    target = path[candidate:candidate + 1].copy()
                    target[:, :3] *= 1. + extension_m / displacements[candidate]
                    extension_attempted = True
                    try:
                        command, _ = grasp_waypoint(solver, reference, current, hand, palm, target,
                                                     cup=cup, entry_offset=entry_offset, tick=native_tick, taught_pose=taught_pose)
                    except IKError:
                        pass  # Use the existing stall recovery when the extended target is unreachable.
                    else:
                        waypoint = candidate
                        applied_extension = extension_m
            lift_now = stalled and lift_available and not applied_extension
            duration = None
            path_commands = None
            if not end_planning and waypoint is not None and not lift_now:
                forecast_seconds = (waypoint + 1) / FPS
                duration = max(replan_period, 1 / FPS if one_update else forecast_seconds)
                if timed_chunk and not applied_extension:
                    references = commands[np.minimum(frame + 1 + np.arange(chunk_steps), pick.commit)]
                    path_commands, path_times = timed_grasp_commands(solver, references, current, hand,
                                                                     blended_goals, waypoint, cup)
                    duration = float(path_times[-1])
            preview.prediction(job, pick.side, np.vstack((palm[:3, 3], goals[:, :3, 3])), stamp,
                               reference_frame=frame)
            row = dict(side=pick.side, image_monotonic_ns=stamp, target_visible=observed["target_visible"],
                       **({"d435_bowl": observed["bowl"]} if bowl_position else {}),
                       observed_palm_xyz_m=palm[:3, 3].tolist(), raw_goal_xyz_m=goals[-1, :3, 3].tolist(),
                       palm_local_path=path.tolist(), prediction_translation_m=float(displacements[0]),
                       path_extent_m=path_extent, convergence_extent_m=convergence_extent,
                       selected_waypoint=None if duration is None else waypoint + 1, planned_motion_seconds=duration,
                       **({"waypoint_times_s":path_times[1:].tolist()} if path_commands is not None else {}),
                       stall_goal_extension_m=applied_extension, dwell_ns=dwell_ns,
                       **({"orientation_source": "taught_grasp"} if final_position else
                          {"prediction_rotation_rad": float(np.linalg.norm(path[0, 3:]))}), prediction_converged=convergence_extent <= tolerance,
                       measured_stationary=check["converged"],
                       inference_ms=inference_ms, observation_attempt=attempt, received_age_ms=received_age_ns / 1e6)
            if duration is not None and path_commands is None and command is None:
                command, _ = grasp_waypoint(solver, reference, current, hand, palm, path[waypoint:waypoint + 1],
                                            cup=cup, entry_offset=entry_offset, tick=native_tick, taught_pose=taught_pose)
            if duration is not None and duration < forecast_seconds:
                # Execute just this update's share of the robot-I/O joint interpolation.
                arm = ARM_INDICES[hand]
                command[arm] = current[arm] + (command[arm] - current[arm]) * (duration / forecast_seconds)
            if pending is not None and monotonic_ns() - stamp <= max_age_ns:
                # Plan from the pending endpoint, then begin at the position acknowledged by robot I/O.
                motion.last_receipt = motion.waypoint_receipt(pending[0], cut=end_planning or lift_now)
                motion.last_command = current = np.asarray(motion.last_receipt["command"])
                pending = None
                after = max(after, motion.last_receipt["sent_ns"])
            if lift_now and monotonic_ns() - stamp <= max_age_ns:
                lift, times, _ = stall_lift_trajectory(solver, current, palm, data["taught_joints"][pick.commit],
                                                      hand, recovery["lift_m"], recovery["lift_seconds"])
            age_ns = monotonic_ns() - stamp
            log.write(json.dumps(dict(row, command_age_ms=age_ns / 1e6)) + "\n")
            age_ns = monotonic_ns() - stamp
            if age_ns > max_age_ns:
                attempt = retry_observation(age_ns)
                settled, stall, extension_attempted = previous_state
                next_replan = monotonic()
                continue
            tick += 1
            attempt = 1
            if end_planning:
                feedback = settled_grasp_command(motion, solver, hand, after, config, goals[-1, :3, 3],
                                                 wrist.get("grasp_position_tolerance_m") or tolerance)
                if feedback is None:
                    raise ObservationUnavailable("手首DPの指令後に掌の静止を確認できませんでした")
                write(step_dir(job) / "convergence.json", feedback)
                break
            if lift_now:
                lift_available = False
                if not extension_m:
                    stall = None
                motion.segment(pick.side + "_pick_stall_lift", lift, times)
            elif duration is not None:
                label = pick.side + "_wrist_dp"
                if one_update or replan_lead:
                    if path_commands is None:
                        goal = motion.apply_fingers(command)
                        segment = motion.begin_waypoint(label, current, goal, duration)
                        path_times, rows = [0., duration], [current, goal]
                    else:
                        rows = motion.apply_fingers(path_commands)
                        rows[0] = current
                        segment = motion.begin_segment(label, rows, path_times)
                    sent_ns = monotonic_ns()
                    pending = (segment, sent_ns, path_times, rows)
                    current = rows[-1]
                    if not one_update:
                        next_replan = sent_ns / 1e9 + max(0., duration - replan_lead)
                    continue
                motion.segment(label, np.stack((current, command)), [0., duration])
            current = motion.last_command
            after = max(after, motion.last_receipt["sent_ns"])
    offset = solver.forward(current)[hand] @ np.linalg.inv(nominal[pick.commit, hand])
    rejoin = min(rejoin_by, pick.hold_until + wrist["rejoin_frames"])
    tail = rejoin_grasp(solver, commands, nominal, data["taught_joints"], pick, rejoin, offset, current)
    return np.vstack((current, tail)) if len(tail) else current[None]


def correct_grasp(job, config, policy, bundle, stop):
    handoff, data = load_approach(job)
    pick = Phase(**handoff["pick"])
    motion = RemoteMotion.for_skill(job, stop)
    # A correction that converges immediately can retain the last approach command.
    motion.last_receipt = job["inputs"]["approach_receipt"]
    motion.last_command = np.array(motion.last_receipt["command"])
    commands, times = data["commands"], data["times"]
    if motion.last_receipt["frame"] != pick.handoff or not np.array_equal(commands[pick.handoff], motion.last_command):
        raise ValueError("Wrist correction does not start at the last approach command")
    result = {}
    if MODE == "recorded":
        if config.get("cup_pick", {}).get("waypoint_selection") in ("first", "first_unreached"):
            name = pick.side + "-cup"
            observed = job.ask("observe-recorded-wrist", side=pick.side, target=name, bundle=bundle.name)
            palms = np.asarray(observed["palms"])
            path = policy.predict_grasp(config, name, observed, palms)
            goals = root_path(palms[-1], path)
            preview.mask_inputs(job, pick.side, name, observed["masks"])
            preview.prediction(job, pick.side, np.vstack((palms[-1, :3, 3], goals[:, :3, 3])),
                               observed["stamps"][-1], fixture=True)
            result.update(recorded_prediction=dict(side=pick.side, palm_local_path=path.tolist()),
                          checkpoint_sha256=config["grasps"][name]["checkpoint_sha256"], horizon=len(path))
        else:
            client = RecordedGraspCheck(job, config, bundle, policy.infer)
            result["recorded_prediction"] = client.recorded_prediction(pick.side)
        rows = slice(pick.handoff, pick.commit + 1)
        motion.segment(pick.side + "_wrist_dp", commands[rows], times[rows], first_frame=pick.handoff)
        patch = commands[pick.commit:pick.commit + 1]
    else:
        patch = correct_live_grasp(job, config, policy, pick, data, handoff["rejoin_by"], motion)
        spec = config["grasps"][pick.side + "-cup"]
        result["checkpoint_sha256"] = spec["checkpoint_sha256"]
        if "horizon" in spec:
            result["horizon"] = spec["horizon"]
    dest = step_dir(job)
    checksum = save_arrays(dest / "correction.npz", commands=patch)
    write(dest / "correction.json", dict(side=pick.side, approach_step=job["inputs"]["approach"], sha256=checksum))
    return dict(result, **boundary_result(job, motion, pick.handoff, pick.commit, "correction"))


class WristDP:
    name = "trajectory/wrist-dp"

    def __init__(self, policy, bundle):
        self.policy, self.bundle = policy, bundle

    def health(self):
        return self.policy.health()

    def handle(self, route, job):
        if route in {"right-cup-dp3","left-cup-dp3","chasen-dp3","kettle-dp3","chakin-dp3","caddy-dp3"}:
            from .chasen_model import infer
            rule = read(profile_path(job))[route.replace("-","_")]
            return self.policy._worker.submit(infer, rule, job["args"]["pair"],
                                              origin=job["args"].get("origin"),
                                              measured_state=job["args"].get("measured_state"),
                                              base_pose=job["args"].get("base_pose"),
                                              closure=job["args"].get("closure", False),
                                              pregrasp=job["args"].get("pregrasp", False)).result(timeout=5)
        if route == "identity":
            return dict(self.health(), bundle=self.bundle.name)
        if route == "infer":
            args = job["args"]
            return self.policy.infer(args["observation"], args.get("context", {}))
        if route == "reset":
            self.policy.reset()
            return {"status": "reset"}
        if route == "check-pickup-target" or route in {"approach-chasen", "approach-tall-tea-bowl", "approach-flat-tea-bowl"}:
            from .pickup import approach
            with watching(job) as stop:
                if route == "check-pickup-target":
                    return approach(job, job["args"]["pickup"], self.policy, stop, check_only=True)
                return approach(job, route.removeprefix("approach-"), self.policy, stop)
        if route in {"grasp-right-cup", "grasp-left-cup", "grasp-kettle", "grasp-chakin", "grasp-chasen"}:
            with watching(job) as stop:
                config = taught.grasp_profile(read(profile_path(job)), MODE)
                name = route.removeprefix("grasp-")
                spec = config["grasps"][name]
                if spec["policy"] == "cup_pick":
                    from .cup_pick import grasp
                    self.policy.prepare_cup(config, spec)
                    predict = self.policy.predict_cup
                else:
                    from .grasp_path import grasp
                    self.policy.prepare_grasp(config, name)
                    predict = self.policy.predict_grasp
                return dict(grasp(job, config, name, predict, stop), service=self.name, operation=route)
        if route != "correct-grasp":
            raise ValueError("Unknown wrist DP operation")
        with watching(job, on_failure=lambda: abort_motion(job)) as stop:
            config = taught.grasp_profile(read(profile_path(job)), MODE)
            result = correct_grasp(job, config, self.policy, self.bundle, stop)
            return dict(result, service=self.name, operation=job["operation"])
