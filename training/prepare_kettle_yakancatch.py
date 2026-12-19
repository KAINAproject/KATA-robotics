"""Add the YakanCatch left-hand approaches to the fixed-depth final-position dataset."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from rosbags.rosbag2 import Reader

from kata.detection import NoTarget
from kata.grasp_observation import GraspMasks
from kata.modules import read, write
from kata.operator_observation import camera_mount
from kata.recorded_grasps import wrist_images
from kata.trajectory.grasp_path import unpack_grasp_masks, wrist_mask_encoder
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from policies.common.training_contract import sha256
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
from prepare_kettle_grasp_position import GEOMETRY, RECORDINGS, depth_at, window_data
from train_cup_grasp_position import SOURCE, SPLITS, WORK, checked


def approach_depth(bag, session, channels, start, codec, geom, mount):
    # Retain a single unobstructed depth observation before both wrist exposures.
    for attempt in range(6):
        try:
            center, shot = depth_at(bag, session, channels, start + attempt*100_000_000, codec, geom, mount)
            return center, dict(shot, depth_attempts=attempt+1)
        except NoTarget:
            if attempt == 5:
                raise


@torch.inference_mode()
def prepare():
    torch.set_num_threads(2)
    dest = WORK / 'dataset'
    dest.mkdir(exist_ok=False)
    base = Path('/kettle-run')
    training = read(base / 'training.json')
    meta = read(checked(base / 'dataset/manifest.json', training['dataset_sha256']))
    if meta['schema'] != 'kata-kettle-body-final-xyz-v1':
        raise ValueError('Expected the original tea kettle final-XYZ dataset')
    with np.load(checked(base / 'dataset/windows.npz', meta['windows_sha256'])) as data:
        chunks = [dict(data)]
    copyfile(checked(base / 'goal.pt', training['checkpoint_sha256']), WORK / 'baseline.pt')
    cfg = read(SOURCE / 'library/profiles/sadocomplete.json')
    geom = read(checked(GEOMETRY, meta['geometry_sha256']))
    checked(Path('/reference/d435_mount.json'), geom['mount_sha256'])
    checked(SOURCE / 'compat/replay/pick_place_vision.py', meta['detector_sha256'])
    mount = camera_mount(geom, Path('/reference'))
    folder = RECORDINGS / 'yakancatch'
    session = read(folder / 'manifest.json')
    catalog = read(Path('/yakan-path/manifest.json'))
    if (catalog['root_frame'] != meta['root_frame'] or catalog['palm_link'] != 'L_hand_base_ver.6'
            or catalog['encoder_sha256'] != meta['encoder_sha256'] or catalog['mask_sha256'] != meta['mask_sha256']
            or session['cameras']['wrist_left']['serial'] != cfg['cameras']['wrist']['left_serial']
            or not session['clean_shutdown'] or session['drops']):
        raise ValueError('YakanCatch recording or left wrist feature contract differs from the tea dataset')
    codec = Ros2CdrCodec()
    receipts = {}
    with np.load(checked(Path('/yakan-path/windows.npz'), catalog['windows_sha256'])) as archive:
        windows = {k:archive[k] for k in ('episodes','split','timestamps_ns','goals','palms','image')}
    for seg in session['segments']:
        ep = seg['episode_index']
        split, = [s for s in SPLITS if ep in catalog['split'][s]]
        eid = 2000 + ep
        path = folder / seg['name']
        if seg['sha256'] != catalog['raw_sha256'][seg['name']]:
            raise ValueError(f'YakanCatch episode {ep} differs from its wrist recording')
        checked(next(path.glob('*.mcap')), seg['sha256'])
        record = dict(session='yakancatch', episode=ep, split=split, mcap_sha256=seg['sha256'])
        receipts[str(eid)] = record
        with Reader(path) as bag:
            channels = {c.topic:c for c in bag.connections}
            try:
                center, shot = approach_depth(bag, session, channels, seg['first_timestamp_ns'], codec, geom, mount)
            except NoTarget as exc:
                record['excluded'] = str(exc)
                print('yakancatch', ep, split, str(exc), flush=True)
                continue
        # The archived goal is the final measured left palm of this approach-only demonstration.
        # Use only wrist pairs captured after the episode's single D435 exposure.
        ids = windows['episodes'] == ep
        if set(windows['split'][ids]) != {split}:
            raise ValueError(f'YakanCatch episode {ep} is missing or changes split')
        ids &= windows['timestamps_ns'][:,0] > shot['depth_ns']
        times = windows['timestamps_ns'][ids]
        if not len(times):
            raise ValueError(f'No causal wrist pair for YakanCatch episode {ep}')
        goal, = np.unique(windows['goals'][ids,:3,3], axis=0)
        chunk = window_data(f'yakancatch/{ep}', split, eid, times, windows['palms'][ids],
                            windows['image'][ids], goal, center)
        chunks.append(chunk)
        record.update(shot, rows=len(times), grasp_xyz_m=goal.tolist(), wrist_source='observed left wrist mask',
                      label='last measured left palm of the YakanCatch approach')
        print('yakancatch', ep, split, len(times), flush=True)
    data = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    # Encode the original JPEG pairs with the same mask, rectification, encoder and
    # batch of two as live. Older path archives used a separate feature extraction loop.
    checked(Path('/encoder/policy.pt'), meta['encoder_sha256'])
    visual, enc_cfg = load_umi_encoder(Path('/encoder'), 'cuda')
    encode = wrist_mask_encoder(visual, enc_cfg, 'left')
    masker = GraspMasks(None, {})
    masker.prepare(cfg, 'kettle')
    for eid, record in {**meta['tea_takes'], **receipts}.items():
        indices = np.flatnonzero(data['episodes'] == int(eid))
        if not len(indices):
            continue
        images = wrist_images(record, data['timestamps_ns'][indices])
        for i in indices:
            pair = [(int(t), images[t], None) for t in data['timestamps_ns'][i]]
            _, encoded = masker.segment(cfg, 'kettle', pair, eid)
            masks = torch.from_numpy(np.stack(unpack_grasp_masks(encoded))[:,None]).cuda()
            data['image'][i] = encode(masks).cpu().numpy()
    splits = {s:np.unique(data['episodes'][data['split']==s]).tolist() for s in SPLITS}
    rows = {s:int(np.count_nonzero(data['split']==s)) for s in SPLITS}
    if (any(not any(r['split']==s and 'rows' in r for r in receipts.values()) for s in SPLITS)
            or sum(map(len,splits.values())) != len(set().union(*splits.values()))
            or len(set(data['keys'])) != len(data['keys'])
            or not all(np.isfinite(data[k]).all() for k in ('image','target','palms','fixed_object_root_m'))):
        raise ValueError('Incomplete or overlapping YakanCatch dataset')
    np.savez_compressed(dest/'windows.npz', **data)
    write(dest/'manifest.json', dict(meta, schema='kata-kettle-body-yakancatch-final-xyz-v1',
          parent_dataset_sha256=training['dataset_sha256'], baseline_checkpoint_sha256=training['checkpoint_sha256'],
          wrist_features='original left wrist JPEG pairs encoded with the live wrist mask and encoder',
          yakancatch_session_sha256=sha256(folder/'manifest.json'), yakancatch_path_sha256=sha256(Path('/yakan-path/manifest.json')),
          yakancatch_takes=receipts, rows=rows, split=splits, windows_sha256=sha256(dest/'windows.npz'),
          preparer_sha256=sha256(Path(__file__))))
    print('combined windows', rows, flush=True)


if __name__ == '__main__':
    prepare()
