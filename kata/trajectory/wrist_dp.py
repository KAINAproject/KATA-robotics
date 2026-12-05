"""Cup-grasp trajectory skill with synchronized observations and an in-process GPU policy."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from policies.reference_replay.cupmovev3_umi_contract import CAMERAS, service_identity
from policies.reference_replay.pick_place_phases import FINGER_JOINTS, Phase
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.reference_replay.visual_servo_dp import VisualServoClient, local_goal, play_pick
from kata.modules import MODE, profile_path, read, step_dir, watching, write
from kata.motion_client import RemoteMotion, abort_motion
from . import preview
from .artifacts import boundary_result, load_approach, save_arrays


class GraspObservations(VisualServoClient):
    def __init__(self, job, config, bundle, infer):
        settings = config["refinement"]
        if Path(settings["checkpoint"]).name != bundle.name:
            raise ValueError("Wrist skill profile differs from the loaded checkpoint")
        self.job, self.bundle = job, bundle
        self.expected = service_identity(read(bundle / "refinement.json"))
        self.timeout = settings["timeout_seconds"]
        self.predict = infer
        self.observations = self

    def history(self, after_ns, stop, *, timeout):
        message = self.job.ask("observe-wrist-history", after_ns=after_ns, timeout=timeout)
        identity = {key: message[key] for key in ("detector_sha256", "camera_sha256")}
        samples = []
        for row in message["history"]:
            frames = [SimpleNamespace(**row["cameras"][name]) for name in CAMERAS]
            samples.append(SimpleNamespace(cameras=frames, joints=np.array(row["joints"]),
                                           joint_monotonic_ns=row["joint_monotonic_ns"], monotonic_ns=row["monotonic_ns"],
                                           wire=row, identity=identity))
        return samples

    def infer_history(self, side, history, solver):
        poses = [solver.forward(sample.joints) for sample in history]
        rows = []
        for sample, palms in zip(history, poses, strict=True):
            row = dict(sample.wire, palms=palms.tolist())
            joints = row.pop("joints")
            if self.expected.get("finger_input", True):
                row["fingers"] = np.asarray(joints)[FINGER_JOINTS].tolist()
            rows.append(row)
        observation = dict(history=rows, **history[-1].identity)
        response = self.predict(observation, {"side": side}, timeout=self.timeout)
        action, response = self.result(side, response)
        return action, response, poses[-1]

    def recorded_prediction(self, side):
        case = self.job.ask("observe-recorded-wrist", side=side, bundle=self.bundle.name)
        response = self.predict(case["observation"], {"side": side}, timeout=self.timeout)
        action, _ = self.result(side, response)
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


def correct_grasp(job, config, client, stop):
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
    rejoin = pick.commit
    if MODE == "recorded":
        result["recorded_prediction"] = client.recorded_prediction(pick.side)
        rows = slice(pick.handoff, pick.commit + 1)
        motion.segment(pick.side + "_wrist_dp", commands[rows], times[rows], first_frame=pick.handoff)
    else:
        solver = TablePinocchioIK(np.eye(4), config["ik"])
        motion.fingers = commands[pick.handoff, FINGER_JOINTS].copy()
        with (step_dir(job) / "wrist_refinement.jsonl").open("x", buffering=1) as log:
            def record(entry):
                log.write(json.dumps(entry, allow_nan=False) + "\n")
                if "raw_goal_xyz_m" in entry:
                    points = [entry["observed_palm_xyz_m"], entry["raw_goal_xyz_m"]] if entry["raw_goal_xyz_m"] is not None else []
                    preview.prediction(job, pick.side, points, entry["image_timestamp_ns"])
            commands, rejoin = play_pick(config, solver, SimpleNamespace(joints=data["taught_joints"]), client,
                                         pick, commands, data["nominal"], times, motion, motion, stop,
                                         record, handoff["rejoin_by"], update_from=pick.handoff)
    dest = step_dir(job)
    patch = commands[pick.commit:max(pick.commit + 1, rejoin)]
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
        if route == "identity":
            return dict(self.health(), bundle=self.bundle.name)
        if route == "infer":
            args = job["args"]
            return self.policy.infer(args["observation"], args.get("context", {}))
        if route == "reset":
            self.policy.reset()
            return {"status": "reset"}
        if route in {"grasp-right-cup", "grasp-left-cup"}:
            from .cup_pick import grasp
            with watching(job) as stop:
                config = read(profile_path(job))
                name = route.removeprefix("grasp-")
                self.policy.prepare_cup(config, config["grasps"][name])
                result = grasp(job, config, name, self.policy.predict_cup, stop)
                return dict(result, service=self.name, operation=route)
        if route in {"grasp-kettle", "grasp-chakin"}:
            from .grasp_path import grasp
            with watching(job) as stop:
                config = read(profile_path(job))
                name = route.removeprefix("grasp-")
                self.policy.prepare_grasp(config, name)
                result = grasp(job, config, name, self.policy.predict_grasp, stop)
                return dict(result, service=self.name, operation=route)
        if route != "correct-grasp":
            raise ValueError("Unknown wrist DP operation")
        with watching(job, on_failure=lambda: abort_motion(job)) as stop:
            config = read(profile_path(job))
            client = GraspObservations(job, config, self.bundle, self.policy.infer)
            result = correct_grasp(job, config, client, stop)
            return dict(result, service=self.name, operation=job["operation"])
