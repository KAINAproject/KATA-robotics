"""Add measured tea grasp goals to the matching hand's episode-disjoint cup dataset."""
from pathlib import Path
import os
import sys

import numpy as np
import torch
from segmenter import WristMasks
from cup_path import encode
from train_cup_grasp_position import SOURCE, SPLITS, WORK, checked
from kata.cup_grasp_mask import cup_masks
from kata.modules import read, write
from kata.operator_observation import camera_mount
from kata.recorded_grasps import aligned, read_grasp_take, wrist_images
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.common.training_contract import sha256
from policies.reference_replay.pick_place_vision import localize_depth_cup
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.yakancatch_left_path import load_wrist_encoder

# The selected teaching is used for training. The other take and the separate
# recording session provide independent checkpoint selection and final evaluation.
TAKES = {'right': [('sadoCompletev0.1', 6, 1006, 'train', 0, 21), ('sadoCompletev0.1', 2, 1002, 'dev', 0, 21),
                   ('sadoCompletev0.2', 0, 1100, 'test', 0, 21)],
         # Both handover shots follow the measured kettle release. The shorter
         # v0.1 take ends before the left bowl grasp; CupMove supplies development episodes.
         'left': [('sadoCompletev0.1', 6, 1006, 'train', 78, 101), ('sadoCompletev0.2', 0, 1100, 'test', 68, 95)]}


def closure(times, joints, origin, side):
    fingers = [KAINA_COMMAND_NAMES.index(side+'_'+name) for name in ('index_mp','index_pip','middle_mp','middle_pip')]
    flex = np.rad2deg(np.abs(joints[:,fingers]).mean(axis=1))
    for i in np.flatnonzero((flex[:-1] < 12) & (flex[1:] >= 12)) + 1:
        stop = np.searchsorted(times, times[i]+200_000_000)
        if times[i] > origin+4_000_000_000 and stop < len(times) and np.all(flex[i:stop] >= 12):
            return int(times[i])
    raise ValueError(f'No sustained {side} finger closure in the cup approach')


def episode(name, number, episode_id, split, begin, end, config, geometry, models, side):
    solver, detector, encoder, enc_cfg = models
    folder = Path('/recordings')/name
    hand = ('right','left').index(side)
    mount = camera_mount(geometry,Path('/reference'))
    def locate(frame):
        anchors, quality = localize_depth_cup(frame,mount,geometry['planning'],handover=side=='left')
        name = 'handover_cup' if side=='left' else 'right_cup'
        return anchors[name][:3,3],quality[name]
    origin, frames, measured, shot = read_grasp_take(folder,number,begin,end,config,side,Ros2CdrCodec(),locate)
    bowl = np.array(shot['center_m'])
    depth_ns = shot['depth_ns']
    times, wrist = np.array(sorted(measured)), np.array(sorted(frames))
    joints, jpegs = np.stack([measured[t] for t in times]), [frames[t] for t in wrist]
    if min(len(wrist),len(times))<2 or (np.diff(times)<=0).any() or (np.diff(wrist)<=0).any():
        raise ValueError('Missing or reordered tea measurements')
    if (name,number) == (config['reference']['session'],config['reference']['episode']):
        checksum = config['grasp_control']['recording_sha256']
        landmarks = read(checked(Path('/sadocomplete/grasp-approaches')/checksum/'manifest.json',checksum))
        annotation = landmarks['grasps'][side+'-cup']
        if begin != annotation['approach_frame']/config['reference']['fps']:
            raise ValueError('The depth shot must match the live pre-approach frame')
        commit = origin+100_000_000*annotation['grasp_frame']
        label = 'verified tea teaching grasp'
    else:
        commit = closure(times,joints,origin+begin*1_000_000_000,side)
        label = 'first sustained 12-degree finger closure, followed by palm lift'
    goal_q, good = aligned(np.array([commit]),times,joints)
    if not good[0]:
        raise ValueError('No measured palm at grasp')
    goal = solver.forward(goal_q[0])[hand,:3,3]
    if label == 'verified tea teaching grasp':
        np.testing.assert_allclose(goal,annotation['grasp_xyz_m'],atol=.0001)
    lift = joints[(times>commit)&(times<commit+3_500_000_000)][::5]
    if not len(lift) or max(solver.forward(q)[hand,2,3] for q in lift) < goal[2]+.025:
        raise ValueError('No lift after labeled tea grasp')
    # Sample actual images immediately before each 10 Hz tick. Reject gaps in either history.
    ticks = np.arange(round(begin*10),(commit-origin)//100_000_000+1)
    index = np.searchsorted(wrist,origin+ticks*100_000_000,side='right')-1
    index = index.clip(0,len(wrist)-1)
    stamp = wrist[index]
    measured,good = aligned(stamp,times,joints)
    poses = np.stack([solver.forward(q)[hand] for q in measured])
    gap = np.diff(stamp)
    ids = np.flatnonzero(good[1:] & good[:-1] & (gap>=75e6) & (gap<=125e6) & (stamp[:-1]>depth_ns)
                         & (stamp[1:]<=commit) & (np.linalg.norm(poses[1:,:3,3]-goal,axis=1)<=.15)) + 1
    if not len(ids):
        raise ValueError('Missing aligned approach windows')
    pairs = ids[:,None] + [-1,0]
    features = {}
    unique = np.unique(pairs)
    for start in range(0,len(unique),12):
        batch = unique[start:start+12]
        masks = cup_masks(detector,[jpegs[index[i]] for i in batch],hand)
        features.update(zip(batch,encode(encoder,enc_cfg,masks),strict=True))
    key = name+'/'+str(number)
    data = dict(keys=np.array([f'{side}/{key}/{t}' for t in stamp[ids]]),source_key=np.repeat(key,len(ids)),
                episodes=np.full(len(ids),episode_id),split=np.repeat(split,len(ids)),tick=ticks[ids],
                timestamps_ns=stamp[pairs],palms=poses[pairs],image=np.stack([[features[i] for i in pair] for pair in pairs]),
                target=np.einsum('ni,nij->nj',goal-poses[ids,:3,3],poses[ids,:3,:3]).astype(np.float32),
                goal_root_m=np.repeat(goal[None],len(ids),axis=0),fixed_bowl_root_m=np.repeat(bowl[None],len(ids),axis=0))
    receipt = dict(shot,split=split,source_sha256=shot['depth_mcap_sha256'],label=label,grasp_ns=commit,
                   bowl_xyz_m=bowl.tolist(),grasp_xyz_m=goal.tolist(),rows=len(ids))
    return data,receipt


@torch.inference_mode()
def live_left_features(config, data, takes, detector):
    from kata.grasp_observation import GraspMasks
    from kata.trajectory.grasp_path import unpack_grasp_masks, wrist_mask_encoder
    from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
    root = Path('/reference/visual_servo_dp')
    identity = read(root/'refinement.json')
    checked(root/'camera.json',identity['camera_sha256'])
    checked(root/'cup_hand/weights/best.pt',identity['detector_sha256'])
    masker = GraspMasks(detector,identity)
    masker.prepare(config,'left-cup')
    visual, cfg = load_umi_encoder(Path('/encoder'),'cuda')
    encode_pair = wrist_mask_encoder(visual,cfg,'left')
    for eid in np.unique(data['episodes']):
        ids = np.flatnonzero(data['episodes']==eid)
        images = wrist_images(takes[str(eid)],data['timestamps_ns'][ids])
        for i in ids:
            times = data['timestamps_ns'][i]
            pair = [(int(t),images[t],None) for t in times]
            # At 1 Hz each update contains two new exposures, even when the
            # offline dataset also includes an overlapping window 100 ms later.
            _, packed = masker.segment(config,'left-cup',pair,str(data['keys'][i]))
            binary = torch.from_numpy(np.stack(unpack_grasp_masks(packed))[:,None]).cuda()
            data['image'][i] = encode_pair(binary).cpu().numpy()


if __name__ == '__main__':
    torch.set_num_threads(2)
    if sys.argv[1:] not in ([], ['left']):
        raise SystemExit('Expected an optional left hand')
    side = 'left' if sys.argv[1:] else 'right'
    folder = WORK/'dataset'
    folder.mkdir(exist_ok=True)
    if (folder/'manifest.json').exists() or (WORK/'goal.pt').exists():
        raise FileExistsError('Prepare into a new tea run')
    parent = Path('/goal-run')
    meta = read(parent/'dataset/manifest.json')
    if meta['schema'] != f'kata-{side}-cup-final-xyz-v1':
        raise ValueError('The goal dataset belongs to a different hand')
    trained = read(parent/'training.json')
    checked(parent/'dataset/manifest.json',trained['dataset_sha256'])
    initial = checked(parent/'goal.pt',trained['checkpoint_sha256'])
    config = read(SOURCE/'library/profiles/sadocomplete.json')
    geometry = read(checked(SOURCE/'library/cup-grasp-d435.json',meta['geometry_sha256']))
    checked(Path('/reference/d435_mount.json'),geometry['mount_sha256'])
    checked(Path('/encoder/policy.pt'),meta['encoder_sha256'])
    checked(Path('/reference/visual_servo_dp/cup_hand/weights/best.pt'),meta['mask_sha256'])
    encoder, enc_cfg = load_wrist_encoder(Path('/encoder'),'cuda',side)
    models = (TablePinocchioIK(np.eye(4),config['ik']),WristMasks(),encoder,enc_cfg)
    with np.load(checked(parent/'dataset/windows.npz',meta['windows_sha256'])) as raw:
        chunks = [dict(raw)]
    takes = {}
    for name,number,episode_id,split,begin,end in TAKES[side]:
        chunk,receipt = episode(name,number,episode_id,split,begin,end,config,geometry,models,side)
        chunks.append(chunk)
        takes[str(episode_id)] = receipt
        print(name,number,split,receipt['rows'],flush=True)
    data = {k:np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    if side == 'left':
        receipts = {str(row['episode_id']):dict(row,center_m=row['bowl_xyz_m']) for row in meta['episodes'].values()
                    if 'bowl_xyz_m' in row} | takes
        live_left_features(config,data,receipts,models[1])
        meta.update(takes=receipts,wrist_features='paired original left wrist JPEGs through the live binary mask and encoder')
    splits = {s:sorted(set(data['episodes'][data['split']==s].tolist())) for s in SPLITS}
    rows = {s:int((data['split']==s).sum()) for s in SPLITS}
    np.savez_compressed(folder/'windows.npz',**data)
    # Carry the initialization into this run so training and verification use exactly the selected weights.
    from shutil import copyfile
    copyfile(initial,WORK/'initial.pt')
    write(folder/'manifest.json',dict(meta,split=splits,rows=rows,tea_takes=takes,initial_sha256=trained['checkpoint_sha256'],
          reference_center_m=takes['1006']['bowl_xyz_m'],reference_grasp_m=takes['1006']['grasp_xyz_m'],
          parent_run=os.environ['GOAL_RUN_HOST'],base_manifest_sha256=trained['dataset_sha256'],
          tea_preparer_sha256=sha256(Path(__file__)),windows_sha256=sha256(folder/'windows.npz')))
