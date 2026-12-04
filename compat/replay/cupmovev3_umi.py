"""Read the live UMI observation contract for CupMovev3 without robot commands."""

import base64
from contextlib import closing
import time

import numpy as np

from kata.http_client import request_json
from tools.pointcloud_reference_baseline import read
from .cupmovev3_umi_contract import CAMERAS, service_identity
from .pick_place_hybrid import ROOT
from .visual_servo_dp import VisualServoClient


FINGERS = np.r_[7:19, 26:38]
from kata.observations import CameraFrame, Observation, UmiObservationReader, history_pair, joint_at, synchronized_samples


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
