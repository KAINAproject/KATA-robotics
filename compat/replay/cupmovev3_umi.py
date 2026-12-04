"""Read the live UMI observation contract for CupMovev3 without robot commands."""

import base64
from bisect import bisect_left
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from itertools import product
from threading import Lock
import time

import numpy as np

from kata.http_client import request_json
from policies.common.shared_memory import FrameSequenceUnavailable, SharedMemoryRgbReader
from tools.pointcloud_reference_baseline import read
from .cupmovev3_umi_contract import CAMERAS, service_identity
from .pick_place_hybrid import ROOT
from .pick_place_refinement import recent_wrist_frames
from .visual_servo_dp import VisualServoClient


FINGERS = np.r_[7:19, 26:38]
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

    def history(self, after_ns, stop, *, timeout):
        if self.previous is not None:
            after_ns = max(after_ns, self.previous.monotonic_ns + PERIOD_NS - PERIOD_TOLERANCE_NS)
        deadline = time.monotonic() + timeout
        while not stop.is_set():
            cutoff = time.monotonic_ns() - int(self.cameras['max_age_ms'] * 1e6)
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


class UmiVisualServoClient(VisualServoClient):
    def __init__(self, config):
        settings = config['refinement']
        self.url = settings['url']
        self.timeout = settings['timeout_seconds']
        self.expected = service_identity(read(ROOT / settings['checkpoint'] / 'refinement.json'))
        self.observations = UmiObservationReader(config['cameras'])

    def close(self):
        self.observations.close()

    def infer_history(self, side, history, solver):
        palms = [solver.forward(sample.joints) for sample in history]
        rows = []
        for sample, poses in zip(history, palms, strict=True):
            sources = {camera: dict(session_id=frame.session_id, sequence=frame.sequence, monotonic_ns=frame.monotonic_ns,
                                    jpeg_b64=base64.b64encode(frame.jpeg).decode('ascii'))
                       for camera, frame in zip(CAMERAS, sample.cameras, strict=True)}
            row = dict(monotonic_ns=sample.monotonic_ns, joint_monotonic_ns=sample.joint_monotonic_ns,
                       palms=poses.tolist(), cameras=sources)
            if self.expected.get('finger_input', True):
                row['fingers'] = sample.joints[FINGERS].tolist()
            rows.append(row)
        response = request_json('POST', self.url + '/infer', {'observation': {'history': rows}, 'context': {'side': side}},
                                timeout=self.timeout)
        local, response = self.result(side, response)
        return local, response, palms[-1]


def live_check(config, stop):
    from kaina_policy.integrations.zenoh import Ros2CdrZenohAdapter
    from .pinocchio_ik import TablePinocchioIK

    settings = config['refinement']
    if settings.get('model_input') != 'umi':
        raise ValueError('Select a CupMovev3 UMI profile for this status check')
    solver = TablePinocchioIK(np.eye(4), config['ik'])
    with closing(UmiVisualServoClient(config)) as client:
        health = client.health()
        transport = {**config['zenoh'], 'allow_command_publish': False, 'shadow_mode': True}
        with closing(Ros2CdrZenohAdapter(transport, client.observations.add_joint)) as adapter:
            adapter.start()
            reports = []
            for side in ('right', 'left') * 3:
                after = time.monotonic_ns() if client.observations.previous is None else client.observations.previous.monotonic_ns + 1
                history = client.observations.history(after, stop, timeout=config['cameras']['wait_seconds'])
                if history is None:
                    if not adapter.latest_joint_state():
                        raise ValueError('UMI requires fresh measured robot joint feedback; none was received')
                    raise ValueError('UMI cameras and measured joint feedback did not form a fresh synchronized history')
                action, response, _ = client.infer_history(side, history, solver)
                reports.append(dict(side=side, status=response['status'], latency_ms=response['inference_ms'],
                                    action=action.tolist(), cache_hits=response['cache_hits'],
                                    history_spacing_ms=(history[1].monotonic_ns-history[0].monotonic_ns)/1e6,
                                    camera_sequences=[[frame.sequence for frame in row.cameras] for row in history]))
    return dict(status='ok', measurements=reports, model=health, gain=settings['gain'], robot_commands_sent=False)
