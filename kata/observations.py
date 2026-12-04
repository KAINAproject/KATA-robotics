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
    left, right, gemini = cameras
    for anchor in left:
        tick = anchor.monotonic_ns
        measured = joint_at(tick, joints)
        if measured is None or abs(measured[0] - tick) > SPAN_NS:
            continue
        others = [[frame for frame in frames if abs(frame.monotonic_ns - tick) <= SPAN_NS]
                  for frames in (right, gemini)]
        matches = []
        for right_frame, gemini_frame in product(*others):
            stamps = (tick, measured[0], right_frame.monotonic_ns, gemini_frame.monotonic_ns)
            if max(stamps) - min(stamps) <= SPAN_NS:
                matches.append((abs(stamps[2] - tick) + abs(stamps[3] - tick), right_frame, gemini_frame))
        if matches:
            _, right_frame, gemini_frame = min(matches, key=lambda item: item[0])
            yield Observation((anchor, right_frame, gemini_frame), measured[1], measured[0])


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
        wrists = []
        for side in ('left', 'right'):
            try:
                images = recent_wrist_frames(self.cameras, side, cutoff)
            except (FileNotFoundError, KeyError, ValueError):
                images = []
            wrists.append([CameraFrame(frame['session_id'], frame['frame_number'], frame['monotonic_ns'],
                                      frame['timestamp_ns'], jpeg) for frame, jpeg in images])
        frames = []
        try:
            latest = self.gemini.read()
        except FrameSequenceUnavailable:
            latest = None
        if latest is not None:
            for seq in range(latest['sequence'], max(0, latest['sequence'] - 8), -1):
                try:
                    frame = latest if seq == latest['sequence'] else self.gemini.read(seq)
                except FrameSequenceUnavailable:
                    break
                if (frame is None or frame['session_id'] != latest['session_id'] or frame['monotonic_ns'] < cutoff
                        or (frame['width'], frame['height']) != (1280, 720)
                        or not frame['color'].startswith(b'\xff\xd8')):
                    break
                frames.append(CameraFrame(frame['session_id'], seq, frame['monotonic_ns'], frame['timestamp_ns'], frame['color']))
        return (*wrists, frames)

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
