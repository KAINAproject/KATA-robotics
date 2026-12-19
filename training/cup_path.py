"""Build measured +100 … +1000 ms grasp-side palm targets from the validated Cup Pick recordings."""
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from rosbags.rosbag2 import Reader
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from geometry import ROOT as CALIBRATION
from segmenter import WristMasks
from kata.cup_grasp_mask import cup_masks
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.interfaces.kaina import KAINA_POLICY_JOINT_NAMES
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import RELATIVE_PALM, anchor_grasp_io
from policies.wrist_dp.ee_mask_resnet import precision_context
from policies.wrist_dp.yakancatch_left_path import load_wrist_encoder
from training.wrist_dp.cache_cupmovev3_umi_servo import ENCODER, ENCODER_DIGEST

DATA = Path('/dataset')
WORK = Path('/work')
STEP_NS = 100_000_000


@lru_cache(maxsize=None)
def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Input digest mismatch: {path}')
    return path


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def encode(encoder, cfg, masks):
    plane = torch.as_tensor(masks, device='cuda').float()[:, None]
    plane = F.interpolate(plane, size=(512, 512), mode='nearest')
    rgb = plane.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode(), precision_context(cfg):
        return encoder(rgb).float().cpu().numpy()


def joint_stream(row, low, high):
    source = Path('/recordings') / Path(row['source_session']).name / row['source_segment']
    checked(next(source.glob('*.mcap')), row['source_mcap_sha256'])
    stamps, joints = [], []
    codec = Ros2CdrCodec()
    with Reader(source) as bag:
        channel, = [c for c in bag.connections if c.topic == '/joint_states']
        for _, stamp, msg in bag.messages(connections=[channel], start=low, stop=high):
            stamps.append(stamp)
            joints.append(codec.deserialize_joint_state(msg, KAINA_POLICY_JOINT_NAMES)['joint_positions'])
    ts, q = np.asarray(stamps), np.asarray(joints)
    if len(ts) < 2 or (np.diff(ts) <= 0).any() or not np.isfinite(q).all():
        raise ValueError(f"Unusable measured joints in {row['source_key']}")
    return ts, q


def joints_at(want, ts, q, max_gap):
    hi = np.searchsorted(ts, want).clip(0, len(ts)-1)
    lo = np.maximum(0, hi-1)
    span = ts[hi]-ts[lo]
    valid = (want >= ts[0]) & (want <= ts[-1]) & ((span <= max_gap) | (ts[hi] == want))
    frac = ((want-ts[lo]) / np.maximum(1, span)).clip(0., 1.)
    return q[lo] + frac[..., None]*(q[hi]-q[lo]), valid


def episode(row, split, side, folder, detector, encoder, cfg, solver, max_gap):
    hand = ('right', 'left').index(side)
    camera = ('left', 'right').index(side)
    with np.load(checked(folder / row['timing_path'], row['timing_sha256'])) as data:
        stamps = data['wrist_' + side]
        ticks = data['tick']
        state_before, state_after = data['state_before'], data['state_after']
    with np.load(checked(folder / row['path'], row['sha256'])) as data:
        image_bytes = data['image_bytes'][:, camera]
        source_frames = data['source_frame_index']
        observed = data['observed']
    commit = int(row['grasp_anchor_timestamp_ns'])
    end, = np.flatnonzero(ticks == commit)
    if source_frames[end] != row['landmarks']['commit']:
        raise ValueError('Preclosure boundary does not match the teaching')
    ts, q = joint_stream(row, int(min(ticks[0], state_before[0]))-max_gap, int(max(commit, state_after[end]))+max_gap)
    joint, good = joints_at(stamps, ts, q, max_gap)
    endpoint, _ = joints_at(np.asarray(commit), ts, q, max_gap)
    anchor_xyz = solver.forward(endpoint)[hand,:3,3]
    np.testing.assert_allclose(anchor_xyz, row['grasp_anchor_xyz_m'], atol=.00005)
    ids = np.flatnonzero(good & observed & (image_bytes > 0) & (stamps > 0) & (stamps < commit))
    ids = ids[ids <= end]
    features, visible = {}, {}
    with ZipFile(checked(folder / row['jpeg_path'], row['jpeg_sha256'])) as archive:
        for first in range(0, len(ids), 12):
            batch = ids[first:first+12]
            masks = cup_masks(detector, [archive.read(f'{i:06}_{camera}.jpg') for i in batch], hand)
            for i, feature, mask in zip(batch, encode(encoder, cfg, masks), masks, strict=True):
                features[i], visible[i] = feature, bool(mask.any())
    palms = {i: solver.forward(joint[i])[hand] for i in ids}
    records = []
    for i in ids:
        if i-1 not in features or not visible[i] or not 75_000_000 <= stamps[i]-stamps[i-1] <= 125_000_000:
            continue
        want = stamps[i] + STEP_NS*np.arange(1,11)
        future_ns = np.minimum(want, commit)
        future, valid = joints_at(future_ns, ts, q, max_gap)
        world = np.stack([solver.forward(j)[hand] for j in future])
        if not valid[0] or np.linalg.norm(world[:,:3,3] - anchor_xyz,axis=1).max() > .15:
            continue
        history = np.stack([palms[i-1], palms[i]])
        if np.linalg.norm(history[:,:3,3] - anchor_xyz,axis=1).max() > .15:
            continue
        reached = want >= commit
        terminal = valid & reached & (np.cumsum(reached) == 1)
        local = np.linalg.inv(history[-1]) @ world
        goal = np.column_stack([local[:,:3,3], Rotation.from_matrix(local[:,:3,:3]).as_rotvec()])
        records.append(dict(keys=f"{side}/{row['source_key']}/{stamps[i]}", episodes=row['episode_index'],
                            source_key=row['source_key'], split=split, tick=int(i), timestamps_ns=stamps[i-1:i+1],
                            target_ns=future_ns, palms=history, joints=joint[i-1:i+1], target=goal.astype(np.float32),
                            valid=(valid & ~reached) | terminal, terminal=terminal, image=np.stack([features[i-1],features[i]])))
    return records


def prepare():
    if any(WORK.glob('*/training/path.pt')):
        raise FileExistsError('This run already has trained weights. Prepare a new output directory.')
    verification = read(DATA/'verification.json')
    if verification['status'] != 'passed':
        raise ValueError('The spatial Cup Pick dataset must be verified')
    checked(ENCODER/'policy.pt', ENCODER_DIGEST)
    manifests, training_keys, heldout = {}, set(), set()
    for side in ('right', 'left'):
        filename = DATA/(side+'_hand')/'manifest.json'
        manifest = read(checked(filename, verification['splits'][side]['manifest_sha256']))
        manifests[side] = manifest
        training_keys.update(r['source_key'] for r in manifest['splits']['train'])
        heldout.update(r['source_key'] for r in manifest['splits']['val'])
    if training_keys & heldout:
        raise ValueError('The original train and validation sessions overlap')
    families = defaultdict(list)
    for key in sorted(training_keys):
        families[key.rsplit('/',1)[0]].append(key)
    # Keep the original held-out episodes for the final test. Select checkpoints on other source episodes.
    rng = np.random.default_rng(140)
    dev = {str(k) for group in families.values() for k in rng.choice(group, max(1,round(.15*len(group))),replace=False)}
    detector = WristMasks()
    solver = TablePinocchioIK(np.eye(4))
    for side, manifest in manifests.items():
        folder = DATA/(side+'_hand')
        out = WORK/side/'dataset'
        out.mkdir(parents=True,exist_ok=True)
        encoder, cfg = load_wrist_encoder(ENCODER, 'cuda', side)
        max_gap = int(manifest['synchronization_policy']['max_state_bracket_ms'] * 1e6)
        rows, skipped = [], []
        for group, episodes in manifest['splits'].items():
            for e in episodes:
                split = 'test' if group == 'val' else 'dev' if e['source_key'] in dev else 'train'
                items = episode(e, split, side, folder, detector, encoder, cfg, solver, max_gap)
                if not items:
                    skipped.append(e['source_key'])
                rows.extend(items)
                print(side, e['source_key'], split, len(items), flush=True)
        data = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
        data['blank'] = encode(encoder, cfg, np.zeros((1,224,392),bool))[0]
        np.savez_compressed(out/'windows.npz', **data)
        profile = f'cup_pick_{side}_path_10x6_v1'
        splits = {s:sorted(set(data['episodes'][data['split']==s].tolist())) for s in ('train','dev','test')}
        if set(splits['test']) != {r['episode_index'] for r in manifest['splits']['val']}:
            raise ValueError(f'No visible held-out samples for one or more {side} episodes')
        original = {g:[dict(episode_index=r['episode_index'],source_key=r['source_key'],source_mcap_sha256=r['source_mcap_sha256'])
                       for r in items] for g,items in manifest['splits'].items()}
        write(out/'manifest.json', dict(profile=profile, split=splits,
              rows={s:int((data['split']==s).sum()) for s in splits}, original=original,
              dev_source_keys=sorted(dev), omitted_sources=skipped, input_sha256=digest(folder/'manifest.json'),
              encoder_sha256=ENCODER_DIGEST, mask_sha256=digest(CALIBRATION/'cup_hand/weights/best.pt'),
              camera_sha256=digest(CALIBRATION/'camera.json'), anchor_dp_io=anchor_grasp_io(side),
              max_training_joint_bracket_ms=max_gap/1e6, windows_sha256=digest(out/'windows.npz')))
        train = WORK/side/'training'
        train.mkdir(exist_ok=True)
        write(WORK/side/'config.json', dict(profile=profile, grasp_side=side, dataset=str(out), run=str(train),
              preparer='/source/training/cup_path.py', observation_pose=RELATIVE_PALM,
              horizon=10, epochs=96, batch_size=64, learning_rate=.0008,
              seed=140, unet_dims=[32,64,96], diffusion_steps=32, ddim_ticks=[31,26,22,17,13,8,4,0],
              sample_seeds=[156,31,67,293], step_ns=STEP_NS, inference_entry_radius_m=.10,
              training_radius_m=.15, selection='development episodes only, mean position mm + 1.5*rotation deg',
              supervision='10 future measured palm poses relative to current measured palm; terminal held at preclose'))
        del encoder
        print(side, {s:int((data['split']==s).sum()) for s in splits}, flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    prepare()
