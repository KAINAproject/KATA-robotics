"""Interpolate segments at the command rate and repeat live targets between updates."""
from collections import deque
from functools import partial
import logging
from threading import Condition, Event, Lock, Thread
import time
from uuid import UUID, uuid4

import numpy as np
from .commands import CommandStream, home_speed
from .forearm_integral import FOREARM, ArmIntegral, ForearmGuard
from .detection import RunSignal
from .teaching_feedback import FeedbackSubscriptions
from .journal import CommandJournal
from .modules import MODE, alive, profile_path, read, run_dir, serve, watching, write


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


def caddy_closure_guard(guard, times=None):
    from policies.reference_replay.pinocchio_ik import TablePinocchioIK
    warned = False

    def report(error):
        nonlocal warned
        if not np.isfinite(error):
            raise RuntimeError("棗の握り込み中の実測が不正です")
        if error > tolerance and not warned:
            logging.warning("棗の握り込み中の位置差 %.1f mm（目安 %.1f mm）", error*1000, tolerance*1000)
            warned = True

    if "fingertips_xyz_m" in guard:
        ref = np.asarray(guard["fingertips_xyz_m"], dtype=float)
        tolerance = float(guard["tolerance_m"])
        if times is None or ref.shape != (len(times), 3, 3) or not np.isfinite(ref).all() or not 0 < tolerance <= .015:
            raise ValueError("Invalid timed caddy fingertip targets")
        solver = TablePinocchioIK(np.eye(4))
        def check_fingers(measured, elapsed=0.):
            target = np.array([np.interp(elapsed, times, axis) for axis in ref.reshape(len(times), 9).T]).reshape(3, 3)
            errors = np.linalg.norm(solver.right_fingertips(measured) - target, axis=1)
            report(errors.max())
        return check_fingers
    if "targets_xyz_m" in guard:
        targets = np.asarray(guard["targets_xyz_m"], dtype=float)
        if times is None or targets.shape != (len(times), 3) or not np.isfinite(targets).all():
            raise ValueError("Invalid timed caddy closure targets")
    else:
        targets = np.asarray([guard["target_xyz_m"]], dtype=float)
        times = [0.]
    tolerance = float(guard["tolerance_m"])
    limit = .020 if "lid_in_palm_m" in guard or guard.get("tracking_point") == "ee" else .015
    if targets.ndim != 2 or targets.shape[1] != 3 or not np.isfinite(targets).all() or not 0 < tolerance <= limit:
        raise ValueError("Invalid caddy closure target")
    solver = TablePinocchioIK(np.eye(4))

    midpoint = solver.right_grip_midpoint_offset() if guard.get("thumb_index_midpoint") else np.zeros(3)

    if "lid_in_palm_m" in guard:
        midpoint = np.asarray(guard["lid_in_palm_m"], dtype=float)
        if midpoint.shape != (3,) or not np.isfinite(midpoint).all():
            raise ValueError("Invalid recorded caddy landmark")

    def check(measured, elapsed=0.):
        target = np.array([np.interp(elapsed, times, axis) for axis in targets.T])
        pose = solver.forward(measured)[0]
        point = (solver.right_index_ee_midpoint(measured) if guard.get("index_ee_midpoint")
                 else pose[:3, 3] + pose[:3, :3] @ midpoint)
        distance = np.linalg.norm(point - target)
        report(distance)

    return check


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
        settings = self.settings["execution"].get("arm_integral")
        integral = None
        if not self.recorded and settings and settings["enabled"]:
            integral = ArmIntegral(settings, self.settings.get("ik", {}).get("command_joint_limits_rad", {}))
        self.stream = CommandStream(self.adapter, self.settings["execution"], self.stop, integral=integral)
        self.worker = Thread(target=self.run, name="robot-command")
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
        guard = caddy_closure_guard(job["caddy_guard"], times) if job["label"] == "caddy_finger_closure" else None
        key = str(UUID(job["segment_id"]))
        with self.condition:
            self.check()
            if key in self.accepted:
                return self.accepted[key]
            if self.current is not None or job["step"] < self.highest_step:
                raise ValueError("Another or newer segment is active")
            self.highest_step = job["step"]
            self.current = dict(key=key, times=times, joints=joints, label=job["label"], origin=None, guard=guard)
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
            forearm_guard = None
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
                        if not self.recorded and label in FOREARM:
                            if forearm_guard is None or forearm_guard.index != FOREARM[label]:
                                forearm_guard = ForearmGuard(self.stream, FOREARM[label])
                        else:
                            forearm_guard = None
                    elif self.stream.previous is not None:
                        target, label = self.stream.nominal, "hold"
                    else:
                        deadline = time.monotonic() + period
                        continue
                    speed = home_speed(self.stream.settings) if label.startswith("home") else None
                    guard = segment.get("guard") if segment else None
                    if guard is not None:
                        guard = partial(guard, elapsed=elapsed)
                    else:
                        guard = forearm_guard
                    measured = self.stream.send(target, deadline, speed=speed, measured_guard=guard)
                    stamp = time.monotonic_ns()
                    journal.record(label, self.stream.previous, measured, nominal=target,
                                   measured_ns=self.stream.last_check[0], segment_id=segment["key"] if segment else None,
                                   elapsed=elapsed if segment else None)
                    if self.recorded:
                        self.on_joint(dict(_event_type="joint_state", joint_state_received_monotonic_ns=stamp,
                                           joint_positions=target.tolist()))
                    if segment is not None:
                        self.last = dict(elapsed=elapsed, sent_ns=stamp, command=target.tolist())
                        if elapsed >= float(ts[-1]):
                            self.complete(segment)
                deadline += period
                if self.recorded:
                    continue
                repeat_at = deadline - period / 2
                if self.stop.wait(max(0., repeat_at - time.monotonic())):
                    break
                if time.monotonic() < deadline:
                    measured = self.stream.send(target, repeat_at, speed=speed, measured_guard=guard)
                    journal.record("repeat", self.stream.previous, measured, nominal=target,
                                   measured_ns=self.stream.last_check[0])
        except InterruptedError:
            pass
        except Exception as exc:
            self.fault = str(exc)
            if self.stream.last_check is not None:
                stamp, measured, last_sent, attempted = self.stream.last_check
                write(self.directory/"motion-fault.json", dict(stamp_ns=str(stamp), measured=measured.tolist(),
                      last_sent=None if last_sent is None else last_sent.tolist(), attempted=attempted.tolist(),
                      reason=self.fault))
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
        if not self.recorded and (self.fault or (self.directory/"cancelled").exists()):
            with self.feedback_lock:
                recent = list(self.joints)
            if recent:
                write(self.directory/"motion-feedback.json", recent)
        command_hz = self.stream.settings["command_hz"]
        result = dict(service="robot-io", command_hz=command_hz,
                      publish_hz=command_hz if self.recorded else 2 * command_hz,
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
        received_ns = time.monotonic_ns()
        if route == "inspect-joints":
            from kaina_policy.integrations.zenoh import Ros2CdrZenohAdapter
            config = read(profile_path(job))
            adapter = Ros2CdrZenohAdapter(dict(config["zenoh"], allow_command_publish=False, shadow_mode=True),
                                          lambda _: None)
            with watching(job) as stop:
                stream = CommandStream(adapter, config["execution"], stop)
                try:
                    adapter.start()
                    samples = []
                    deadline = time.monotonic() + config["execution"]["connect_timeout_seconds"]
                    while not stop.is_set():
                        try:
                            joints, stamp = stream.feedback_sample()
                            if not job["args"].get("history"):
                                return dict(joints=joints.tolist(), stamp=stamp)
                            if not samples or stamp > samples[-1][0]:
                                samples.append((stamp, joints.tolist()))
                            if stamp - samples[0][0] >= 250_000_000:
                                return dict(joints=joints.tolist(), stamp=stamp, history=samples)
                        except RuntimeError:
                            if time.monotonic() >= deadline:
                                raise RuntimeError("開始姿勢の新しい関節実測を取得できませんでした")
                        if time.monotonic() >= deadline:
                            raise RuntimeError("開始時の関節履歴を取得できませんでした")
                        stop.wait(.01)
                    raise InterruptedError("停止しました")
                finally:
                    adapter.close()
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
            ready_ns = time.monotonic_ns()
            q, stamp = session.stream.feedback_sample()
            sampled_ns = time.monotonic_ns()
            with session.feedback_lock:
                history = list(session.joints)
            return dict(joints=q.tolist(), stamp=stamp, history=history if job.get("history", True) else [],
                        _io_ns=dict(received=received_ns, ready=ready_ns, sampled=sampled_ns,
                                    history_ready=time.monotonic_ns()))
        raise ValueError("Unknown robot I/O route")

    def close(self):
        self.teaching.close()
        with self.lock:
            if self.session:
                self.session.close()


if __name__ == "__main__":
    serve(RobotIO())
