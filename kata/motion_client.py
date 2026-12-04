"""Trajectory-side contracts for buffered motion and synchronized DP observations."""
from types import SimpleNamespace
import time
from uuid import uuid4
import numpy as np

from policies.reference_replay.cupmovev3_umi_contract import CAMERAS, service_identity
from policies.reference_replay.pick_place_hybrid import ROOT
from policies.reference_replay.visual_servo_dp import VisualServoClient
from .modules import call, read


class RemoteMotion:
    def __init__(self, job, token, stop):
        self.job = dict(job, token=token)
        self.stop = stop
        self.fingers = None
        self.last_command = None
        self.last_receipt = None

    def feedback(self):
        return np.array(call("robot-io", "feedback", dict(self.job, history=False))["joints"])

    def check(self):
        if self.stop.failure:
            raise self.stop.failure
        if self.stop.is_set():
            raise InterruptedError("停止しました")

    def __call__(self, command, label, deadline):
        # The I/O service keeps publishing the last command during inference.
        q = self.apply_fingers(np.asarray(command))
        if self.last_command is None or not np.array_equal(q, self.last_command):
            self.segment(label, q[None], np.array([0.]))
        self.stop.wait(max(0., deadline - time.monotonic()))
        self.check()

    def apply_fingers(self, commands):
        if self.fingers is None:
            return commands
        from policies.reference_replay.pick_place_phases import FINGER_JOINTS
        result = commands.copy()
        result[..., FINGER_JOINTS] = self.fingers
        return result

    def segment(self, label, commands, times, *, settle=0., until=None):
        self.check()
        commands = self.apply_fingers(np.asarray(commands))
        times = np.asarray(times, dtype=float)
        first = float(times[0])
        relative = times - first
        if settle > 0:
            relative = np.r_[relative, relative[-1] + settle]
            commands = np.vstack([commands, commands[-1]])
        key = str(uuid4())
        query = dict(self.job, segment_id=key)
        call("robot-io", "segment", dict(query, commands=commands.tolist(), times=relative.tolist(), label=label))
        while True:
            self.check()
            state = call("robot-io", "state", dict(query, wait=.015 if until else .2))
            reached = until is not None and until()
            if reached and not state["done"]:
                state = call("robot-io", "cut", query)
            if state["done"]:
                self.last_receipt = state
                self.last_command = np.array(state["command"])
                if reached:
                    return first + state["elapsed"], self.last_command.copy()
                return None


class RemoteWrist(VisualServoClient):
    def __init__(self, job, config):
        settings = config["refinement"]
        self.job = job
        self.url = settings["url"]
        self.timeout = settings["timeout_seconds"]
        self.expected = service_identity(read(ROOT / settings["checkpoint"] / "refinement.json"))
        self.observations = self

    def history(self, after_ns, stop, *, timeout):
        message = call("perception", "history", dict(self.job, after_ns=after_ns, timeout=timeout),
                       timeout=timeout + 5)
        samples = []
        for row in message["history"]:
            frames = [SimpleNamespace(**row["cameras"][name]) for name in CAMERAS]
            samples.append(SimpleNamespace(cameras=frames, joints=np.array(row["joints"]),
                                           joint_monotonic_ns=row["joint_monotonic_ns"], monotonic_ns=row["monotonic_ns"],
                                           wire=row, identity={k:message[k] for k in ("detector_sha256","camera_sha256")}))
        return samples

    def infer_history(self, side, history, solver):
        poses = [solver.forward(sample.joints) for sample in history]
        rows = []
        for sample, palms in zip(history, poses, strict=True):
            row = dict(sample.wire, palms=palms.tolist())
            joints = row.pop("joints")
            if self.expected.get("finger_input", True):
                row["fingers"] = np.asarray(joints)[np.r_[7:19,26:38]].tolist()
            rows.append(row)
        body = dict(observation=dict(history=rows, **history[-1].identity), context={"side":side})
        response = call("wrist-dp", "infer", body, timeout=self.timeout)
        action, response = self.result(side, response)
        return action, response, poses[-1]
