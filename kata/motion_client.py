"""Yield planned segments to Executor and resume at the actual I/O receipt."""
import time
from uuid import uuid4

import numpy as np


def palm_travel_clock(commands, relative, solver, pacing):
    """Match the mean speed of the travelling palm, retaining pauses and per-interval limits."""
    if len(relative) < 2:
        return relative
    positions = np.stack([solver.forward(q)[:, :3, 3] for q in commands])
    travel = np.linalg.norm(np.diff(positions, axis=0), axis=2)
    dt = np.diff(relative)
    length = travel.sum(axis=0).max()
    if length < .001 or np.any(dt <= 0):
        return relative
    target = length / pacing["target_mean_palm_speed_m_s"]
    minimum = np.maximum(dt / pacing["max_rate"], travel.max(axis=1) / pacing["peak_palm_speed_m_s"])
    # Preserve holds and finger-only motion in mixed teaching sections.
    stationary = travel.max(axis=1) < .001 * dt
    minimum[stationary] = dt[stationary]
    moving_dt = np.where(stationary, 0., dt)
    if not moving_dt.any():
        return relative
    low, high = 0., target / moving_dt.sum()
    for _ in range(40):
        scale = (low + high) / 2
        if np.maximum(minimum, moving_dt * scale).sum() < target:
            low = scale
        else:
            high = scale
    return np.r_[0., np.cumsum(np.maximum(minimum, moving_dt * high))]


class RemoteMotion:
    def __init__(self, job, stop):
        self.job = job
        self.stop = stop
        self.reference_travel_pacing = None
        self.travel_kinematics = None
        self.smooth_right_cup = False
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

    def begin_waypoint(self, label, start, goal, period, *, ik_target=None, tracking_tolerance_m=None):
        key = self.begin_segment(label, np.stack((start, goal)), np.array([0., period]))
        if ik_target is not None:
            from .trajectory import preview
            side, xyz = ik_target
            preview.ik_command(self.job, key, side, xyz, goal, tracking_tolerance_m=tracking_tolerance_m)
        return key

    def begin_segment(self, label, commands, times):
        self.check()
        key = str(uuid4())
        self.job.ask("begin-motion", segment_id=key, label=label, times=times.tolist(), commands=commands.tolist())
        return key

    def poll_waypoint(self, key):
        self.check()
        receipt = self.job.ask("read-motion", segment_id=key, wait=0.)
        return receipt if receipt["done"] else None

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

    def segment(self, label, commands, times, *, settle=0., until=None, first_frame=None, preview_indices=None, caddy_guard=None):
        self.check()
        commands = self.apply_fingers(np.asarray(commands))
        times = np.asarray(times, dtype=float)
        first = float(times[0])
        relative = times - first
        query = dict(segment_id=str(uuid4()))
        travel_labels = {"taught_reference", "kettle_carry_height", "chakin_carry", "chasen_carry",
                         "chasen_present", "chasen_placement", "kensui_grasp", "kensui_return",
                         "chakin_retreat", "chasen_retreat", "caddy_retreat",
                         "chakin_above_bowl", "chasen_above_bowl", "kensui_pour_approach"}
        if (self.reference_travel_pacing or {}).get("all_reference_travel"):
            if label in travel_labels or label in {"kensui_pour", "kettle_return_lower", "kettle_return_release"}:
                relative = palm_travel_clock(commands, relative, self.travel_kinematics, self.reference_travel_pacing)
        elif self.reference_travel_pacing and first_frame is not None and label in travel_labels:
            # Ceremony frames index preview knots even when the underlying recording runs at 50 Hz.
            knots = np.arange(len(times)) if preview_indices is None else np.asarray(preview_indices)
            durations = np.diff(relative)
            for begin, end in self.reference_travel_pacing["frame_ranges"]:
                lo = max(0, begin - first_frame)
                hi = min(len(knots) - 1, end - first_frame)
                if lo < hi:
                    lower, upper = knots[lo], knots[hi]
                    intervals = durations[lower:upper]
                    pacing = self.reference_travel_pacing
                    rate = pacing["rate"]
                    if "target_mean_palm_speed_m_s" in pacing:
                        # Use the palm travelling furthest over this span, including bimanual moves.
                        poses = np.stack([self.travel_kinematics.forward(q)[:, :3, 3]
                                          for q in commands[lower:upper+1]])
                        travel = np.linalg.norm(np.diff(poses, axis=0), axis=2)
                        length = travel.sum(axis=0).max()
                        if length > .001 and np.all(intervals > 0):
                            target_rate = pacing["target_mean_palm_speed_m_s"] * intervals.sum() / length
                            peak = (travel / intervals[:, None]).max()
                            rate = max(rate, min(target_rate, pacing["max_rate"], pacing["peak_palm_speed_m_s"] / peak))
                    intervals /= rate
            relative = np.r_[0., np.cumsum(durations)]
        # Apply explicit frame speeds after automatic travel pacing, before preview.
        if first_frame is not None and label in travel_labels:
            for begin, end, scale in (self.reference_travel_pacing or {}).get("speed_overrides", []):
                knots = np.arange(len(times)) if preview_indices is None else np.asarray(preview_indices)
                lo, hi = max(0, begin-first_frame), min(len(knots)-1, end-first_frame)
                if lo < hi:
                    if not np.isfinite(scale) or scale <= 0:
                        raise ValueError("Invalid travel speed scale")
                    durations = np.diff(relative)
                    lower, upper = knots[lo], knots[hi]
                    intervals = durations[lower:upper]
                    intervals /= scale
                    if scale > 1 and "peak_palm_speed_m_s" in self.reference_travel_pacing:
                        positions = np.stack([self.travel_kinematics.forward(q)[:, :3, 3]
                                              for q in commands[lower:upper+1]])
                        travel = np.linalg.norm(np.diff(positions, axis=0), axis=2).max(axis=1)
                        np.maximum(intervals, travel / self.reference_travel_pacing["peak_palm_speed_m_s"],
                                   out=intervals)
                    relative = np.r_[0., np.cumsum(durations)]
        if (self.smooth_right_cup and label == "taught_reference" and first_frame in (0,92,150)
                and preview_indices is not None):
            from .trajectory.cup_wrist import pace_right_reach, smooth_right_transfer
            commands = commands.copy()
            joined = first_frame == 92 and len(preview_indices) == 330-92+1
            if joined:
                # Generate the vertical lift geometry, then use one travel
                # clock for the whole path. No braking or new segment at 150.
                smooth_right_transfer(commands, relative.copy(), preview_indices[150-92],
                                      self.travel_kinematics, lift=True)
            end = preview_indices[268-first_frame] if joined or first_frame == 150 else preview_indices[-1]
            smooth_right_transfer(commands, relative, end, self.travel_kinematics,
                                  lift=first_frame == 92 and not joined,
                                  rate=.60 if first_frame in (92,150) else 1.)
            if first_frame == 0:
                pace_right_reach(commands, relative, self.travel_kinematics)
        if first_frame is not None or self.job.get("operation") == "home":
            from .trajectory.preview import section
            indices = slice(None) if preview_indices is None else preview_indices
            section(self.job, query["segment_id"], relative[indices], commands[indices], first_frame)
        if settle > 0:
            relative = np.r_[relative, relative[-1] + settle]
            commands = np.vstack([commands, commands[-1]])
        segment = dict(query, commands=commands.tolist(), times=relative.tolist(), label=label)
        if caddy_guard is not None:
            segment["caddy_guard"] = caddy_guard
        reached = False
        if until is None:
            state = self.job.ask("play-motion", **segment)
        else:
            state = self.job.ask("begin-motion", **segment)
            while not state["done"]:
                self.check()
                state = self.job.ask("read-motion", **query, wait=.015)
                try:
                    reached = until()
                except Exception:
                    if not state["done"]:
                        self.job.ask("cut-motion", **query)
                    raise
                if reached and not state["done"]:
                    state = self.waypoint_receipt(query["segment_id"], cut=True)
        self.last_receipt = state
        self.last_command = np.array(state["command"])
        if reached:
            # Estimate the outgoing velocity on the actual retimed playback clock.
            t = state["elapsed"]
            dt = min(.10, t)
            self.before_cut = (np.array([np.interp(t-dt, relative, col) for col in commands.T]), dt)
            return first + state["elapsed"], self.last_command.copy()

    @classmethod
    def for_skill(cls, job, stop):
        if not job["inputs"]["io"]["ready"]:
            raise ValueError("Motion session has not been opened")
        return cls(job, stop)


def abort_motion(job):
    job.ask("stop-motion")
