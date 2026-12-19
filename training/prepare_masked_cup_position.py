"""Re-encode the same cup approach windows from the original wrist JPEGs as binary bowl masks."""
from pathlib import Path
import os
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from segmenter import WristMasks

from cup_path import checked, digest, encode, read, write
from kata.cup_grasp_mask import cup_masks
from policies.wrist_dp.yakancatch_left_path import load_wrist_encoder

RGB = Path('/rgb-run')
PARENT = Path('/parent')
WORK = Path('/work')
ENCODER = Path('/encoder')
CALIBRATION = Path('/reference/visual_servo_dp')
MASK_ENCODING = 'rectified_binary_cup_mask'
MASK_SHAPE = (224, 392)


def prepare(side, detector, prior_results):
    name = side+'-cup'
    prior = RGB/name
    src = prior/'dataset'
    receipt = read(prior/'training/training.json')
    checked(prior/'rgb_xyz.json', receipt['config_sha256'])
    checked(prior/'training/path.pt', receipt['checkpoint_sha256'])
    if receipt['checkpoint_sha256'] != prior_results['sides'][side]['models']['rgb_xyz']['sha256']:
        raise ValueError('Previous evaluation and fitted RGB+XYZ checkpoint differ')
    meta = read(checked(src/'manifest.json', receipt['dataset_sha256']))
    if meta['schema'] != 'kata-cup-wrist-rgb-d435-xyz-v1':
        raise ValueError('Expected paired wrist RGB and measured D435 positions')
    with np.load(checked(src/'windows.npz', meta['windows_sha256'])) as a:
        data = {k:a[k] for k in a.files if k not in ('image', 'blank')}
    parent = PARENT/name/'dataset'
    pm = read(checked(parent/'manifest.json', meta['parent_manifest_sha256']))
    checked(ENCODER/'policy.pt', meta['encoder_sha256'])
    checked(CALIBRATION/'camera.json', meta['wrist_calibration_sha256'])
    checked(CALIBRATION/'cup_hand/weights/best.pt', pm['mask_sha256'])
    with np.load(checked(parent/'windows.npz', meta['parent_windows_sha256'])) as a:
        for field in ('keys', 'source_key', 'tick', 'timestamps_ns', 'split', 'target', 'valid'):
            np.testing.assert_array_equal(data[field], a[field][data['parent_row']])
        np.testing.assert_array_equal(data['baseline_wrist_image'], a['image'][data['parent_row']])
    episodes = Path('/cup-data')/(side+'_hand')
    catalog = read(checked(episodes/'manifest.json', pm['input_sha256']))
    entries = {r['source_key']:r for group in catalog['splits'].values() for r in group}
    encoder, config = load_wrist_encoder(ENCODER, 'cuda', side)
    hand = ('right', 'left').index(side)
    camera = ('left', 'right').index(side)
    features = np.empty_like(data['baseline_wrist_image'])
    hist_shape = data['timestamps_ns'].shape
    packed = np.empty((*hist_shape, int(np.prod(MASK_SHAPE))//8), np.uint8)
    pixels = np.empty(hist_shape, np.int32)
    for key in np.unique(data['source_key']):
        row = entries[key]
        ids = np.flatnonzero(data['source_key'] == key)
        frames = data['tick'][ids, None] + np.array([-1, 0])
        if (frames < 0).any():
            raise ValueError(f'Missing wrist history in {key}')
        with np.load(checked(episodes/row['timing_path'], row['timing_sha256'])) as timing:
            np.testing.assert_array_equal(timing['wrist_'+side][frames], data['timestamps_ns'][ids])
        with ZipFile(checked(episodes/row['jpeg_path'], row['jpeg_sha256'])) as archive:
            for i, pair in zip(ids, frames, strict=True):
                jpegs = [archive.read(f'{frame:06}_{camera}.jpg') for frame in pair]
                masks = cup_masks(detector, jpegs, hand)
                if masks.shape != (2, *MASK_SHAPE) or masks.dtype != np.bool_:
                    raise ValueError('Expected two binary cup masks from the grasping wrist')
                packed[i] = np.packbits(masks.reshape(2, -1), axis=1)
                pixels[i] = masks.sum(axis=(1, 2))
                features[i] = encode(encoder, config, masks)
    if not np.isfinite(features).all():
        raise ValueError('Invalid binary wrist mask features')
    data.update(image=features, blank=encode(encoder, config, np.zeros((1,*MASK_SHAPE),bool))[0],
                wrist_mask_packed=packed, wrist_mask_pixels=pixels)
    dest = WORK/name/'dataset'
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'windows.tmp').open('wb') as file:
        np.savez_compressed(file, **data)
    (dest/'windows.tmp').replace(dest/'windows.npz')
    obs = dict(meta['observation'], inputs=['whole_target_binary_mask', meta['observation']['inputs'][1]],
               wrist_encoding=MASK_ENCODING, wrist_camera=f'wrist_{side}', wrist_mask_shape=list(MASK_SHAPE),
               wrist_preprocessing='calibrated wrist JPEG, YOLO cup/hand at 320 FP16, first cup instance at confidence 0.25, binary mask, nearest resize to 512 square, frozen grasp-side UMI ResNet18')
    visible = {s: int(np.count_nonzero(pixels[data['split'] == s, -1])) for s in meta['split']}
    write(dest/'manifest.json', dict(meta, schema='kata-cup-wrist-mask-d435-xyz-v1', observation=obs,
          windows_sha256=digest(dest/'windows.npz'), rgb_manifest_sha256=receipt['dataset_sha256'],
          rgb_windows_sha256=meta['windows_sha256'], wrist_mask_sha256=pm['mask_sha256'],
          wrist_mask_code_sha256=digest(Path('/source/kata/cup_grasp_mask.py')),
          wrist_landmark_manifest_sha256=pm['input_sha256'], latest_wrist_mask_visible=visible,
          preparation_sha256=digest(Path(__file__))))
    print(f'{name} windows {meta["rows"]}, nonempty current masks {visible}', flush=True)


if __name__ == '__main__':
    if any(WORK.glob('*-cup/dataset/*')) or any(WORK.glob('*-cup/*/path.pt')):
        raise FileExistsError('Prepare masks in a new experiment directory')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    detector = WristMasks()
    if [detector.model.names[i] for i in (0, 1)] != ['cup', 'hand']:
        raise ValueError('Unexpected wrist detector classes')
    results = read(RGB/'results.json')
    for side in ('right', 'left'):
        prepare(side, detector, results)
    write(WORK/'rgb-comparison.json', dict(source=os.environ['RGB_RUN_HOST'], sha256=digest(RGB/'results.json'),
          sample_seeds=results['sample_seeds'], sides=results['sides']))
