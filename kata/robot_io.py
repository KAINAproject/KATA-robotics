"""The sole external Zenoh owner. Interpolate complete segments on a local 50 Hz clock."""
from collections import deque
import json
from threading import Condition, Event, Lock, Thread
import time
from uuid import UUID, uuid4

import numpy as np
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from .commands import CommandStream, home_speed
from .detection import RunSignal
from .teaching_feedback import FeedbackSubscriptions
from .journal import CommandJournal
from .modules import MODE, alive, profile_path, read, run_dir, serve, write


class RecordedTransport:
    """Local feedback simulator; this class never opens a Zenoh session."""
    def __init__(self, seed):
        self.joints = list(seed)

    def start(self):
        pass

    def close(self):
        pass

    def transport_ready(self):
        return True

    def latest_joint_state(self):
        return dict(joint_positions=self.joints, joint_state_received_monotonic_ns=time.monotonic_ns())

    def publish_action(self, joints):
        self.joints = joints
        return {"published":True}


class MotionSession:
    def __init__(self, job):
        self.run_id = job["run_id"]
        self.directory = run_dir(job)
        self.token = str(uuid4())
        self.settings = read(profile_path(job))
        self.stop = RunSignal()
        self.condition = Condition()
        self.feedback_lock = Lock()
        self.joints = deque(maxlen=128)
        self.current = self.last = self.fault = None
        self.accepted = {}
        self.highest_step = 0
        self.ready = Event()
        self.recorded = MODE == "recorded"
        if self.recorded:
            self.adapter = RecordedTransport(job["seed"])
        else:
            from kaina_policy.integrations.zenoh import Ros2CdrZenohAdapter
            self.adapter = Ros2CdrZenohAdapter(dict(self.settings["zenoh"], allow_command_publish=True,
                                                   shadow_mode=False), self.on_joint)
        self.stream = CommandStream(self.adapter, self.settings["execution"], self.stop)
        self.worker = Thread(target=self.run, name="command-50hz")
        self.guard = Thread(target=self.watch_owner, name="run-owner")
        self.worker.start()
        self.guard.start()

    def on_joint(self, sample):
        if sample.get("_event_type") == "joint_state":
            with self.feedback_lock:
                self.joints.append((int(sample["joint_state_received_monotonic_ns"]), list(sample["joint_positions"])))

    def watch_owner(self):
        while not self.stop.wait(.04):
            if not alive(self.directory):
                self.stop.set()
                return

    def check(self):
        if self.fault:
            raise RuntimeError(self.fault)
        if self.stop.is_set():
            raise InterruptedError("指令送信は終了しました")

    def submit(self, job):
        times = np.asarray(job["times"], float)
        joints = np.asarray(job["commands"], float)
        if (times.ndim != 1 or not len(times) or joints.shape != (len(times), 38)
                or times[0] != 0 or np.any(np.diff(times) <= 0) or not np.isfinite(times).all()
                or not np.isfinite(joints).all() or np.max(np.abs(joints)) > 3.14):
            raise ValueError("Invalid timed 38-axis segment")
        key = str(UUID(job["segment_id"]))
        with self.condition:
            self.check()
            if key in self.accepted:
                return self.accepted[key]
            if self.current is not None or job["step"] < self.highest_step:
                raise ValueError("Another or newer segment is active")
            self.highest_step = job["step"]
            self.current = dict(key=key, times=times, joints=joints, label=job["label"], origin=None)
            self.accepted[key] = {"segment_id":key, "done":False}
            self.condition.notify_all()
            return self.accepted[key]

    def segment_state(self, job, *, cut=False):
        with self.condition:
            self.check()
            key = job["segment_id"]
            if cut and self.current and self.current["key"] == key and self.current["origin"] is not None:
                self.complete(self.current)
            if not cut and not self.accepted[key]["done"]:
                self.condition.wait(min(.25, max(0., job.get("wait", 0.))))
                self.check()
            return dict(self.accepted[key])

    def complete(self, segment):
        self.accepted[segment["key"]] = dict(segment_id=segment["key"], done=True, **self.last)
        self.current = None
        self.condition.notify_all()

    def run(self):
        journal = None
        try:
            self.adapter.start()
            limit = time.monotonic() + self.settings["execution"]["connect_timeout_seconds"]
            while not self.stop.is_set():
                try:
                    self.stream.feedback()
                    break
                except RuntimeError:
                    if time.monotonic() >= limit:
                        raise RuntimeError("制御PCの新しい関節状態を取得できませんでした")
                    self.stop.wait(.02)
            journal = CommandJournal(self.directory / "robot-io.jsonl")
            self.ready.set()
            period = 1 / self.settings["execution"]["command_hz"]
            deadline = time.monotonic()
            while not self.stop.wait(max(0., deadline - time.monotonic())):
                with self.condition:
                    segment = self.current
                    if segment is not None:
                        if segment["origin"] is None:
                            segment["origin"] = deadline
                        ts, qs = segment["times"], segment["joints"]
                        elapsed = min(max(0., deadline - segment["origin"]), float(ts[-1]))
                        idx = max(0, np.searchsorted(ts, elapsed, side="right") - 1)
                        target = qs[idx]
                        if idx + 1 < len(ts):
                            weight = (elapsed - ts[idx]) / (ts[idx+1] - ts[idx])
                            target = target + weight * (qs[idx+1] - target)
                        label = segment["label"]
                    elif self.stream.previous is not None:
                        target, label = self.stream.previous, "hold"
                    else:
                        deadline = time.monotonic() + period
                        continue
                    speed = home_speed(self.stream.settings) if label.startswith("home") else None
                    measured = self.stream.send(target, deadline, speed=speed)
                    stamp = time.monotonic_ns()
                    journal.record(label, target, measured, segment_id=segment["key"] if segment else None,
                                   elapsed=elapsed if segment else None)
                    if self.recorded:
                        self.on_joint(dict(_event_type="joint_state", joint_state_received_monotonic_ns=stamp,
                                           joint_positions=target.tolist()))
                    if segment is not None:
                        self.last = dict(elapsed=elapsed, sent_ns=stamp, command=target.tolist())
                        if elapsed >= float(ts[-1]):
                            self.complete(segment)
                deadline += period
        except InterruptedError:
            pass
        except Exception as exc:
            self.fault = str(exc)
        finally:
            self.stop.set()
            self.ready.set()
            try:
                self.adapter.close()
            finally:
                if journal:
                    try:
                        journal.close()
                    except Exception as exc:
                        self.fault = str(exc)
                with self.condition:
                    self.condition.notify_all()

    def close(self):
        self.stop.set()
        self.worker.join()
        self.guard.join()
        result = dict(service="robot-io", command_hz=self.stream.settings["command_hz"],
                      samples=self.stream.count, segments=len(self.accepted),
                      robot_commands_sent=bool(self.stream.count) and not self.recorded, fault=self.fault)
        write(self.directory / "robot-io.json", result)
        return result


class RobotIO:
    name = "robot-io"

    def __init__(self):
        self.lock = Lock()
        self.session = None
        self.teaching = FeedbackSubscriptions()

    def handle(self, route, job):
        if route in {"teaching-open", "teaching-read", "teaching-close"}:
            return self.teaching.handle(route, job)
        if "args" in job:
            args = job["args"]
            if args.keys() & {"run_id", "mode", "profile", "step", "token", "operation", "args"}:
                raise ValueError("Reserved motion arguments")
            job = dict(job, **args)
        directory = run_dir(job)
        with self.lock:
            session = self.session
            if route in {"cancel", "finish"}:
                if route == "cancel" and directory.is_dir():
                    (directory / "cancelled").touch()
                if session is None or session.run_id != job["run_id"]:
                    path = directory / "robot-io.json"
                    return read(path) if path.exists() else {"robot_commands_sent":False, "samples":0}
                result = session.close()
                self.session = None
                if route == "finish" and result["fault"]:
                    raise RuntimeError(result["fault"])
                return result
            if route == "open":
                if not alive(directory):
                    raise InterruptedError("Run owner has stopped")
                if session and session.run_id != job["run_id"] and not alive(session.directory):
                    session.close()
                    self.session = session = None
                if session is None:
                    # A restarted process cannot silently resume an interrupted physical run.
                    with (directory / "io-session").open("x") as marker:
                        marker.write(job["run_id"])
                    self.session = session = MotionSession(job)
            if session is None or session.run_id != job["run_id"]:
                raise ValueError("No matching motion session")
        if route == "open":
            session.ready.wait()
            session.check()
            return {"token":session.token}
        if route != "feedback" and job.get("token") != session.token:
            raise ValueError("Motion session changed")
        session.check()
        if route == "play":
            state = session.submit(job)
            while not state["done"]:
                state = session.segment_state(dict(job, wait=.2))
            return state
        if route == "segment":
            return session.submit(job)
        if route in {"state","cut"}:
            return session.segment_state(job, cut=route=="cut")
        if route == "feedback":
            q, stamp = session.stream.feedback_sample()
            with session.feedback_lock:
                history = list(session.joints)
            return dict(joints=q.tolist(), stamp=stamp, history=history if job.get("history", True) else [])
        raise ValueError("Unknown robot I/O route")

    def close(self):
        self.teaching.close()
        with self.lock:
            if self.session:
                self.session.close()


if __name__ == "__main__":
    serve(RobotIO())
