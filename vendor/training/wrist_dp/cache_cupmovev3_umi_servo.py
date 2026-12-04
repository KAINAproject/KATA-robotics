"""Cache the UMI visual encoder outputs from synchronized CupMovev3 RGB."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from policies.common.training_contract import sha256 as sha
from policies.wrist_dp.cupmovev3_umi_servo import CAMERA_FEATURES, IMAGE_SIZE, encode_masks, load_umi_encoder
from policies.wrist_dp.umi_ee_dp import CAMERAS


ENCODER = Path('models/wrist_dp/pick_place_v23_yolo_umi_ee_e95_20261201/checkpoint')
ENCODER_DIGEST = '274061676eee4f144cbb864870402b1664ee0e392a40b77d57ce123fd6f61dc7'


class CupMasks:
    """Use the deployed CupMovev3 detector with the UMI mask representation."""

    def __init__(self):
        # The experiment container mounts the existing CupMovev3 deployment on PYTHONPATH.
        from geometry import ROOT
        from segmenter import WristMasks

        self.detector = WristMasks()
        self.assets = ROOT
        if [self.detector.model.names[i] for i in (0, 1)] != ['cup', 'hand']:
            raise ValueError('Expected CupMovev3 cup/hand detector weights')

    def decode(self, jpeg, camera):
        if camera < 2:
            return self.detector.camera.decode(jpeg, 1 - camera)
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (720, 1280, 3):
            raise ValueError('Expected native Gemini color JPEG')
        return cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)

    def process(self, triplets):
        images = [self.decode(jpeg, camera) for triplet in triplets for camera, jpeg in enumerate(triplet)]
        results = self.detector.model.predict(images, imgsz=320, device=0, half=True, conf=.25,
                                              retina_masks=True, rect=False, verbose=False)
        masks = np.zeros((len(triplets) * len(CAMERAS), 2, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        counts = np.zeros((len(masks), 2), dtype=np.int32)
        for index, (planes, result) in enumerate(zip(masks, results, strict=True)):
            if result.masks is None:
                continue
            instances = result.masks.data.byte().cpu().numpy()
            classes = result.boxes.cls.int().cpu().numpy()
            for label in range(2):
                first = np.flatnonzero(classes == label)
                if first.size:
                    planes[label] = cv2.resize(instances[first[0]], (IMAGE_SIZE, IMAGE_SIZE),
                                               interpolation=cv2.INTER_NEAREST)
            counts[index] = planes.sum(axis=(1, 2))
        packed = np.packbits(masks.reshape(len(triplets), len(CAMERAS), 2, -1), axis=-1, bitorder='little')
        return packed, counts.reshape(len(triplets), len(CAMERAS), 2)


def check_assets(masks):
    checkpoint = ENCODER / 'policy.pt'
    if sha(checkpoint) != ENCODER_DIGEST:
        raise ValueError('UMI visual encoder checkpoint digest differs')
    detector = masks.assets / 'cup_hand/weights/best.pt'
    calibration = masks.assets / 'camera.json'
    manifest = json.loads((masks.assets / 'refinement.json').read_text())
    assets = dict(umi_checkpoint=ENCODER_DIGEST, yolo_detector=sha(detector), wrist_calibration=sha(calibration))
    if assets['yolo_detector'] != manifest['detector_sha256'] or assets['wrist_calibration'] != manifest['camera_sha256']:
        raise ValueError('Deployed CupMovev3 image preprocessing identity differs')
    return assets


def encode_episode(archive_path, windows, batch, masks, visual, config):
    ticks = sorted({tick for window in windows for tick in (window - 1, window)})
    inverse = {tick: i for i, tick in enumerate(ticks)}
    full_parts, hand_parts, pixel_parts = [], [], []
    with ZipFile(archive_path) as archive:
        for start in range(0, len(ticks), batch):
            triplets = [[archive.read(f'{tick:06d}_{camera}.jpg') for camera in CAMERAS]
                        for tick in ticks[start:start + batch]]
            packed, counts = masks.process(triplets)
            full_parts.append(encode_masks(visual, config, packed).cpu().numpy())
            # Removing the cup channel preserves the detected hand pixels.
            packed[:, :, 0] = 0
            hand_parts.append(encode_masks(visual, config, packed).cpu().numpy())
            pixel_parts.append(counts)
    lookup = [[inverse[tick - 1], inverse[tick]] for tick in windows]
    counts = np.concatenate(pixel_parts)
    return np.concatenate(full_parts)[lookup], np.concatenate(hand_parts)[lookup], counts[lookup], counts


def cache(output, batch):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    dataset = output / 'dataset.json'
    metadata = json.loads(dataset.read_text())
    rows = metadata['rows']
    if metadata['cameras'] != CAMERAS:
        raise ValueError('Prepared cameras differ from the UMI camera order')
    masks = CupMasks()
    assets = check_assets(masks)
    visual, config = load_umi_encoder(ENCODER, 'cuda')
    shape = (len(rows), 2, len(CAMERAS), CAMERA_FEATURES)
    features, hand_only = np.empty(shape, np.float32), np.empty(shape, np.float32)
    pixels = np.empty((*shape[:3], 2), np.int32)
    for episode in sorted({row['episode'] for row in rows}):
        indices = np.flatnonzero([row['episode'] == episode for row in rows])
        windows = [rows[i]['tick'] for i in indices]
        features[indices], hand_only[indices], pixels[indices], counts = encode_episode(
            output / 'rgb' / f'{episode:02d}.zip', windows, batch, masks, visual, config)
        detected = np.count_nonzero(counts[:, :, 0], axis=0)
        print(f'Episode {episode:02d}: cup masks {detected.tolist()} / {len(counts)} per view', flush=True)
    if not np.isfinite(features).all() or not np.isfinite(hand_only).all():
        raise ValueError('Nonfinite UMI visual features')
    np.savez_compressed(output / 'features.npz', image=features, image_hand_only=hand_only, object_pixels=pixels)
    report = dict(dataset_sha256=sha(dataset), rgb_assets=assets, cameras=CAMERAS,
                  image_encoder='KAINA UMI WristDP epoch 95 frozen ResNet18 with spatial softmax',
                  masks='CupMovev3 YOLO cup/hand union, confidence 0.25, 512x512',
                  feature_cache_sha256=sha(output / 'features.npz'))
    (output / 'features.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive')
    cache(args.output, args.batch)
