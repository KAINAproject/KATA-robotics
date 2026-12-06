"""Yield planned segments to Executor and resume at the actual I/O receipt."""
import time
from uuid import uuid4

import numpy as np


class RemoteMotion:
    def __init__(self, job, stop):
        self.job = job
        self.stop = stop
        self.fingers = None
        self.last_command = None
        self.last_receipt = None

    def feedback(self):
        return self.feedback_sample()[0]

    def feedback_sample(self):
        sample = self.job.ask("read-joints", history=False)
        return np.array(sample["joints"]), sample["stamp"]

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

    def begin_waypoint(self, label, start, goal, period):
        self.check()
        key = str(uuid4())
        self.job.ask("begin-motion", segment_id=key, label=label, times=[0., period],
                     commands=[start.tolist(), goal.tolist()])
        return key

    def waypoint_receipt(self, key, *, cut=False):
        route = "cut-motion" if cut else "read-motion"
        while True:
            self.check()
            receipt = self.job.ask(route, segment_id=key, wait=.025)
            if receipt["done"]:
                return receipt
            if cut:
                # Robot I/O claims a newly submitted waypoint on its next 50 Hz tick.
                self.stop.wait(.005)

    def segment(self, label, commands, times, *, settle=0., until=None, first_frame=None):
        self.check()
        commands = self.apply_fingers(np.asarray(commands))
        times = np.asarray(times, dtype=float)
        first = float(times[0])
        relative = times - first
        query = dict(segment_id=str(uuid4()))
        if first_frame is not None or self.job.get("operation") == "home":
            from .trajectory.preview import section
            section(self.job, query["segment_id"], relative, commands, first_frame)
        if settle > 0:
            relative = np.r_[relative, relative[-1] + settle]
            commands = np.vstack([commands, commands[-1]])
        segment = dict(query, commands=commands.tolist(), times=relative.tolist(), label=label)
        reached = False
        if until is None:
            state = self.job.ask("play-motion", **segment)
        else:
            state = self.job.ask("begin-motion", **segment)
            while not state["done"]:
                self.check()
                state = self.job.ask("read-motion", **query, wait=.015)
                reached = until()
                if reached and not state["done"]:
                    state = self.job.ask("cut-motion", **query)
        self.last_receipt = state
        self.last_command = np.array(state["command"])
        if reached:
            return first + state["elapsed"], self.last_command.copy()

    @classmethod
    def for_skill(cls, job, stop):
        if not job["inputs"]["io"]["ready"]:
            raise ValueError("Motion session has not been opened")
        return cls(job, stop)


def abort_motion(job):
    job.ask("stop-motion")
