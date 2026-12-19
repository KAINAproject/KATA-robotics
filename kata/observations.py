"""Synchronize the three cameras with measured joints on the Jetson monotonic clock."""
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from threading import Lock
import time

import numpy as np
from policies.common.shared_memory import FrameSequenceUnavailable, SharedMemoryRgbReader
from kaina_policy.integrations.wrist_cameras import RING_SLOTS

def recent_wrist_frames(camera_config, side, after_ns, *, limit=8):
    settings = camera_config['wrist']
    serial = settings[f'{side}_serial']
    directory = Path('/dev/shm') / f'kaina-wrist-{serial}'
    head = json.loads((directory / 'latest.json').read_text())
    latest = head['frame_number']
    frames = []
    for sequence in range(latest, max(0, latest - limit), -1):
        try:
            metadata, jpeg = (directory / f'{sequence % RING_SLOTS:02d}.frame').read_bytes().split(b'\n', 1)
            frame = json.loads(metadata)
        except (FileNotFoundError, ValueError):
            break  # A writer restart may leave part of the prior ring unavailable.
        if (frame['session_id'] != head['session_id'] or frame['frame_number'] != sequence
                or frame['camera_name'] != f'wrist_{side}' or frame['serial'] != serial
                or any(frame.get(key) != settings[key] for key in ('width', 'height', 'rotation_degrees'))
                or not jpeg.startswith(b'\xff\xd8')):
            break
        timestamp = frame['monotonic_ns']
        if timestamp < after_ns or not 0 <= time.monotonic_ns() - timestamp <= camera_config['max_age_ms'] * 10**6:
            break
        frames.append((frame, jpeg))
    return frames


PERIOD_NS = 100_000_000
SPAN_NS = 50_000_000
PERIOD_TOLERANCE_NS = 25_000_000


@dataclass(frozen=True)
class CameraFrame:
    session_id: str | int
    sequence: int
    monotonic_ns: int
    timestamp_ns: int
    jpeg: bytes


@dataclass(frozen=True)
class Observation:
    cameras: tuple[CameraFrame, ...]
    joints: np.ndarray
    joint_monotonic_ns: int

    @property
    def monotonic_ns(self):
        return self.cameras[0].monotonic_ns


def joint_at(tick, joints):
    if not joints:
        return None
    index = bisect_left(joints, tick, key=lambda item: item[0])
    before = joints[index - 1] if index else None
    after = joints[index] if index < len(joints) else None
    if after is not None and after[0] == tick:
        return after
    if before is not None and after is not None and after[0] - before[0] <= SPAN_NS:
        fraction = (tick - before[0]) / (after[0] - before[0])
        return tick, before[1] + fraction * (after[1] - before[1])
    return min((value for value in (before, after) if value is not None), key=lambda item: abs(item[0] - tick))


def synchronized_samples(cameras, joints):
    left, *others = cameras
    for anchor in left:
        tick = anchor.monotonic_ns
        measured = joint_at(tick, joints)
        if measured is None or abs(measured[0] - tick) > SPAN_NS:
            continue
        nearby = [[frame for frame in frames if abs(frame.monotonic_ns - tick) <= SPAN_NS] for frames in others]
        matches = []
        for group in product(*nearby):
            stamps = (tick, measured[0], *(f.monotonic_ns for f in group))
            if max(stamps) - min(stamps) <= SPAN_NS:
                matches.append((sum(abs(t - tick) for t in stamps[2:]), group))
        if matches:
            _, group = min(matches, key=lambda item: item[0])
            yield Observation((anchor, *group), measured[1], measured[0])


def history_pair(samples, after_ns, previous=None):
    for current in samples:
        if current.monotonic_ns < after_ns:
            continue
        candidates = ([] if previous is None else [previous]) + sorted(
            samples, key=lambda sample: abs(current.monotonic_ns - sample.monotonic_ns - PERIOD_NS))
        for prior in candidates:
            if abs(current.monotonic_ns - prior.monotonic_ns - PERIOD_NS) > PERIOD_TOLERANCE_NS:
                continue
            if all(a.session_id == b.session_id and a.sequence < b.sequence and a.monotonic_ns < b.monotonic_ns
                   for a, b in zip(prior.cameras, current.cameras, strict=True)):
                return prior, current
    return None


def recorded_cup_history(config, target, frame, after_ns):
    """Select two observations in teaching time, using the wrists required by the policy."""
    from . import taught
    from .detection import ObservationUnavailable

    spec = config["grasps"][target]
    if spec["policy"] not in {"cup_pick", "cup_path"} or not spec["start_frame"] <= frame < spec["end_frame"]:
        raise ValueError("Cup observation requested outside its grasp interval")
    info = taught.bundle(config)
    data = taught.arrays("cup-pick/observations.npz", config["cup_pick"]["observation_sha256"])
    if int(data["origin_ns"]) != info["origin_ns"]:
        raise ValueError("Cup observations belong to another episode")
    tick = info["origin_ns"] + round(frame * 1e9 / info["fps"])
    lo, hi = tick - 225_000_000, tick + 400_000_000
    cameras = []
    side = spec["side"]
    # The taking wrist owns the observation clock, including detection retries.
    sides = [side]
    if spec["policy"] == "cup_pick":
        sides.append("left" if side == "right" else "right")
    for wrist in sides:
        name = "wrist_" + wrist
        stamps, offsets = data[name+"_ns"], data[name+"_offsets"]
        begin, end = np.searchsorted(stamps, [lo, hi])
        frames = []
        for i in range(begin, end):
            stamp = int(stamps[i])
            jpeg = data[name+"_jpegs"][offsets[i]:offsets[i+1]].tobytes()
            frames.append(CameraFrame(f"{info['session']}/{info['episode']}/{name}", i+1, stamp, stamp, jpeg))
        cameras.append(frames)
    stamps = data["joint_ns"]
    begin, end = np.searchsorted(stamps, [lo, hi])
    joints = [(int(stamps[i]), data["joints"][i]) for i in range(max(0,begin-1), min(len(stamps),end+1))]
    samples = sorted(synchronized_samples(cameras, joints), key=lambda s: abs(s.monotonic_ns - tick))
    pair = history_pair(samples, max(after_ns, tick-SPAN_NS))
    if pair is None or pair[-1].monotonic_ns > tick+350_000_000:
        raise ObservationUnavailable("教示時刻に対応する手首画像と関節実測を同期できませんでした")
    return pair


def wrist_history(camera_config, side, cutoff, limit=8):
    try:
        frames = recent_wrist_frames(camera_config, side, cutoff, limit=limit)
    except (FileNotFoundError, KeyError, ValueError):
        return []
    return [CameraFrame(meta['session_id'], meta['frame_number'], meta['monotonic_ns'], meta['timestamp_ns'], jpeg)
            for meta, jpeg in frames]


def live_cup_history(config, side, job, stop, after_ns):
    from .detection import ObservationUnavailable
    cameras = config['cameras']
    deadline = time.monotonic() + cameras['wait_seconds']
    while not stop.is_set():
        cutoff = time.monotonic_ns() - cameras['max_age_ms']*1_000_000
        sides = (side, "left" if side == "right" else "right")
        views = [wrist_history(cameras, wrist, cutoff, limit=16) for wrist in sides]
        joints = [(stamp, np.asarray(q)) for stamp,q in job.ask("read-joints", history=True)["history"]]
        pair = history_pair(list(synchronized_samples(views, joints)), after_ns)
        if pair is not None:
            return pair
        if time.monotonic() >= deadline:
            raise ObservationUnavailable("左右手首画像と関節実測を同期できませんでした")
        stop.wait(.008)
    raise InterruptedError("茶碗の観測を停止しました")


def rgbd_slots(reader, cutoff, *, limit=8):
    """Yield committed frames in reverse time order, within one camera session."""
    try:
        latest = reader.read()
    except FrameSequenceUnavailable:
        return
    if latest is None:
        return
    for seq in range(latest["sequence"], max(0, latest["sequence"] - limit), -1):
        try:
            frame = latest if seq == latest["sequence"] else reader.read(seq)
        except FrameSequenceUnavailable:
            break
        if (frame is None or frame["session_id"] != latest["session_id"] or frame["monotonic_ns"] < cutoff
                or (frame["width"], frame["height"]) != (1280, 720)
                or not frame["color"].startswith(b"\xff\xd8")):
            break
        yield frame


def rgbd_history(reader, cutoff, *, limit=8):
    return [CameraFrame(f["session_id"], f["sequence"], f["monotonic_ns"], f["timestamp_ns"], f["color"])
            for f in rgbd_slots(reader, cutoff, limit=limit)]


class UmiObservationReader:
    def __init__(self, cameras):
        self.cameras = cameras
        self.gemini = SharedMemoryRgbReader(cameras['gemini336'])
        self.joints = deque(maxlen=128)
        self.lock = Lock()
        self.previous = None

    def close(self):
        self.gemini.close()

    def add_joint(self, sample):
        if sample.get('_event_type') != 'joint_state':
            return
        stamp = sample['joint_state_received_monotonic_ns']
        positions = np.asarray(sample['joint_positions'], dtype=float)
        if stamp <= 0 or positions.shape != (38,) or not np.isfinite(positions).all():
            return
        with self.lock:
            if not self.joints or stamp > self.joints[-1][0]:
                self.joints.append((stamp, positions))

    def camera_history(self, cutoff):
        wrists = [wrist_history(self.cameras, side, cutoff) for side in ('left', 'right')]
        return (*wrists, rgbd_history(self.gemini, cutoff))

    def history(self, after_ns, stop, *, timeout, fetch_joints=None):
        if self.previous is not None:
            after_ns = max(after_ns, self.previous.monotonic_ns + PERIOD_NS - PERIOD_TOLERANCE_NS)
        deadline = time.monotonic() + timeout
        while not stop.is_set():
            cutoff = time.monotonic_ns() - int(self.cameras['max_age_ms'] * 1e6)
            if fetch_joints is not None:
                for stamp, positions in fetch_joints():
                    self.add_joint({"_event_type":"joint_state", "joint_state_received_monotonic_ns":stamp,
                                    "joint_positions":positions})
            with self.lock:
                joints = list(self.joints)
            if joints and joints[-1][0] >= cutoff:
                samples = list(synchronized_samples(self.camera_history(cutoff), joints))
                result = history_pair(samples, after_ns, self.previous)
                if result is not None:
                    self.previous = result[-1]
                    return result
            if time.monotonic() >= deadline:
                return None
            stop.wait(.008)
        raise InterruptedError('Stopped while waiting for UMI camera and joint history')
