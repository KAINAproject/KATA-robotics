"""Client for the local 50 Hz robot I/O service."""
import time
from uuid import uuid4

import numpy as np

from .modules import call, read, run_dir, step_dir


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

    @classmethod
    def for_skill(cls, job, stop):
        token = read(step_dir(job, "io") / "io.json")["token"]
        return cls(job, token, stop)


def abort_motion(job):
    (run_dir(job) / "cancelled").touch()
    try:
        call("robot-io", "cancel", job, timeout=1)
    except RuntimeError:
        pass
