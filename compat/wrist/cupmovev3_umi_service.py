"""Private KATA inference service for the pinned CupMovev3 UMI palm target."""

import argparse
import base64
import binascii
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256 as image_digest
import json
import zlib
from kata.modules import call, serve
from pathlib import Path
from threading import Lock
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from policies.common.training_contract import sha256
from policies.wrist_dp.cupmovev3_umi_servo import (
    CAMERAS, HISTORY, IMAGE_SIZE, INFERENCE_SEED, SCHEMA, encode_masks, load_servo, load_umi_encoder, predict_encoded,
)
from training.wrist_dp.cache_cupmovev3_umi_servo import ENCODER


NAME = 'wrist_umi_visual_servo_dp'
SIDES = ('right', 'left')
PERIOD_NS = 100_000_000
SPAN_NS = 50_000_000
PERIOD_TOLERANCE_NS = 25_000_000


class CupMoveUmiService:
    def __init__(self, bundle):
        manifest = json.loads((bundle / 'refinement.json').read_text())
        checkpoint = bundle / 'umi.pt'
        if manifest['task'] != 'cupmovev3' or manifest['schema'] != SCHEMA or sha256(checkpoint) != manifest['policy_sha256']:
            raise ValueError('CupMovev3 UMI checkpoint does not match its deployment manifest')
        if sha256(ENCODER / "policy.pt") != manifest["encoder_sha256"]:
            raise ValueError("UMI encoder digest differs")
        self.mask_identity = {k:manifest[k] for k in ("detector_sha256","camera_sha256")}
        self.policy, record = load_servo(checkpoint)
        if not record['use_proprioception'] or self.policy.finger_input is not manifest.get('finger_input', True):
            raise ValueError('The deployed UMI feedback contract differs from its manifest')
        self.visual, self.config = load_umi_encoder(ENCODER, 'cuda')
        self.cache = OrderedDict()
        self.lock = Lock()
        self.identity = dict(name=NAME, task='cupmovev3', schema=SCHEMA, action_steps=1, seed=INFERENCE_SEED, requires_visible_cup=True,
                             checkpoint_sha256=manifest['policy_sha256'], detector_sha256=manifest['detector_sha256'],
                             encoder_sha256=manifest['encoder_sha256'], input_cameras=CAMERAS, history_steps=HISTORY,
                             finger_input=self.policy.finger_input)
        # Warmup and HTTP requests share the same CUDA thread and its cuDNN caches.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cupmovev3-umi')

    def close(self):
        self._worker.shutdown(cancel_futures=True)

    def health(self):
        return dict(status='ok', **self.identity)

    def reset(self):
        with self.lock:
            self.cache.clear()

    @staticmethod
    def decode_history(observation, *, finger_input=True):
        history = observation.get('history')
        if not isinstance(history, list) or len(history) != HISTORY or any(not isinstance(row, dict) for row in history):
            raise ValueError('Expected two synchronized UMI observations')
        ticks, triples, identities, palms, fingers = [], [], [], [], []
        for row in history:
            sources = row.get('cameras')
            if not isinstance(sources, dict) or set(sources) != set(CAMERAS):
                raise ValueError('Expected left wrist, right wrist and Gemini336')
            stamps = [row.get('monotonic_ns'), row.get('joint_monotonic_ns')]
            triple, keys = [], []
            for name in CAMERAS:
                frame = sources[name]
                if not isinstance(frame, dict):
                    raise ValueError(f'Invalid {name} source')
                session, sequence, stamp = (frame.get(field) for field in ('session_id', 'sequence', 'monotonic_ns'))
                if not session or type(sequence) is not int or sequence < 1:
                    raise ValueError(f'Invalid {name} frame identity')
                try:
                    encoded = base64.b64decode(frame['mask_b64'], validate=True)
                    decoder = zlib.decompressobj()
                    plane_size = IMAGE_SIZE ** 2 // 8
                    data = decoder.decompress(encoded, plane_size * 2 + 1)
                    if len(data) != plane_size * 2 or not decoder.eof or decoder.unused_data:
                        raise ValueError("Invalid packed mask length")
                    planes = np.frombuffer(data, dtype=np.uint8).reshape(2, plane_size)
                except (KeyError, TypeError, ValueError, zlib.error, binascii.Error) as exc:
                    raise ValueError(f'Invalid {name} cup/hand masks') from exc
                stamps.append(stamp)
                triple.append(planes)
                keys.append((str(session), sequence, stamp, image_digest(data).digest()))
            if any(type(stamp) is not int or stamp <= 0 for stamp in stamps) or max(stamps) - min(stamps) > SPAN_NS:
                raise ValueError('Camera and measured joint timestamps span more than 50 ms')
            ticks.append(stamps[0])
            triples.append(triple)
            identities.append(tuple(keys))
            palms.append(row.get('palms'))
            if finger_input:
                fingers.append(row.get('fingers'))
            elif 'fingers' in row:
                raise ValueError('This UMI checkpoint accepts palm feedback only')
        if abs(ticks[1] - ticks[0] - PERIOD_NS) > PERIOD_TOLERANCE_NS:
            raise ValueError('UMI observations must span one 10 Hz interval')
        for earlier, latest in zip(*identities, strict=True):
            if earlier[0] != latest[0] or earlier[1] >= latest[1] or earlier[2] >= latest[2]:
                raise ValueError('UMI camera history is reversed, repeated or crosses a camera restart')
        palms = np.asarray(palms, dtype=np.float64)
        if palms.shape != (2, 2, 4, 4) or not np.isfinite(palms).all():
            raise ValueError('Expected two synchronized bimanual palm poses per update')
        fingers = np.asarray(fingers, dtype=np.float32) if finger_input else None
        if fingers is not None and (fingers.shape != (2, 24) or not np.isfinite(fingers).all()):
            raise ValueError('Expected 24 measured finger angles per history step')
        return triples, identities, palms, fingers

    def infer(self, observation, context, *, timeout=None):
        start = perf_counter()
        future = self._worker.submit(self._infer, observation, context)
        try:
            result = future.result(timeout=timeout)
        except TimeoutError as exc:
            future.cancel()
            raise RuntimeError("手首DPの推論がタイムアウトしました") from exc
        return dict(result, inference_ms=(perf_counter() - start) * 1000)

    @torch.inference_mode()
    def _infer(self, observation, context):
        side = context.get('side')
        if side not in SIDES:
            raise ValueError('Expected right or left active hand')
        # Accept recorded/raw clients through the same independent detector.
        if 'detector_sha256' not in observation:
            observation = call("perception", "masks", observation)
        if any(observation.get(k) != v for k,v in self.mask_identity.items()):
            raise ValueError("Perception detector or calibration differs from UMI")
        triples, identities, palms, fingers = self.decode_history(observation, finger_input=self.policy.finger_input)
        features, visibility, hits = [], [], 0
        with self.lock:
            for triple, key in zip(triples, identities, strict=True):
                if key in self.cache:
                    hits += 1
                else:
                    packed = np.asarray(triple, dtype=np.uint8)[None]
                    encoded = encode_masks(self.visual, self.config, packed)[0]
                    self.cache[key] = (encoded, np.any(packed[0, :, 0], axis=1).tolist())
                self.cache.move_to_end(key)
                encoded, visible = self.cache[key]
                features.append(encoded)
                visibility.append(visible)
            while len(self.cache) > 8:
                self.cache.popitem(last=False)
            if not any(visibility[-1]):
                return dict(status='target_not_visible', side=side, action=None, **self.identity,
                            camera_cup_visibility=visibility, cache_hits=hits)
            action = predict_encoded(self.policy, torch.stack(features), palms, fingers, SIDES.index(side))
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError('Expected one finite palm-local XYZ/rotation target')
        return dict(status='visual_target', side=side, action=action.tolist(), **self.identity,
                    camera_cup_visibility=visibility, cache_hits=hits)


def recorded_check(policy, bundle):
    cases = json.loads((bundle / 'recorded_check.json').read_text())
    results = []
    with ZipFile(bundle / 'recorded_rgb.zip') as images:
        for case in cases:
            for tick in case['observation']['history']:
                for camera in tick['cameras'].values():
                    camera['jpeg_b64'] = base64.b64encode(images.read(camera.pop('asset'))).decode('ascii')
            response = policy.infer(case['observation'], case['context'])
            deviation = np.asarray(response['action']) - np.asarray(case['expected_action'])
            position_mm = float(np.linalg.norm(deviation[:3]) * 1000)
            rotation_deg = float(np.rad2deg(np.linalg.norm(deviation[3:])))
            if position_mm > .01 or rotation_deg > .01:
                raise ValueError(f"{response['side']} UMI action differs from replay by {position_mm:.5f} mm / {rotation_deg:.5f} deg")
            results.append(dict(side=response['side'], position_difference_mm=position_mm, rotation_vector_difference_deg=rotation_deg,
                                inference_ms=response['inference_ms']))
    policy.reset()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--port', type=int)
    mode.add_argument('--check', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with closing(CupMoveUmiService(args.bundle)) as policy:
        checks = recorded_check(policy, args.bundle)
        print(json.dumps({**policy.health(), 'recorded_checks': checks}), flush=True)
        if not args.check:
            from kata.trajectory.wrist_dp import WristDP
            serve(WristDP(policy, args.bundle), args.port, max_request_bytes=64 * 1024 * 1024)


if __name__ == '__main__':
    main()
