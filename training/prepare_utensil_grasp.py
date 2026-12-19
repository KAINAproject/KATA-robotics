"""Pair causal right-wrist masks with a single pre-approach depth landmark and measured palm goal."""
from pathlib import Path
import sys

import numpy as np
import torch

from kata.detection import NoTarget
from kata.grasp_geometry import DEPTH_LANDMARKS
from kata.grasp_observation import GraspMasks
from kata.modules import read, write
from kata.operator_observation import camera_mount
from kata.recorded_grasps import aligned, alternate_grasp_reference, checked, digest, read_grasp_take
from kata.trajectory.grasp_path import unpack_grasp_masks, wrist_mask_encoder
from kata.utensil_depth import localize_utensil
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import CHAKIN_IN_PALM, CHASEN_IN_PALM, FINAL_GRASP_XYZ
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
from prepare_kettle_grasp_position import RECORDINGS, window_data
from train_cup_grasp_position import SOURCE, SPLITS, WORK

GEOMETRY = SOURCE/'library/utensil-grasp-d435.json'


def pairs_before(frames, start, commit):
    times = np.array(sorted(t for t in frames if start<t<=commit))
    if len(times) < 2:
        raise ValueError('Missing approach history')
    desired = times - 100_000_000
    hi = np.minimum(times.searchsorted(desired),len(times)-1)
    lo = np.maximum(hi-1,0)
    prev = np.where(abs(times[lo]-desired)<abs(times[hi]-desired),lo,hi)
    gaps = times-times[prev]
    return np.column_stack([times[prev],times])[(gaps>=75_000_000)&(gaps<=125_000_000)]


def refit_for_deployment(*, left_cup=False):
    """Use both genuine demonstrations for deployment after the one-demo transfer evaluation."""
    from shutil import copyfile
    parent = Path('/evaluation-run')
    training = read(parent/'training.json')
    meta = read(checked(parent/'dataset/manifest.json', training['dataset_sha256']))
    if (meta.get('target') not in (('left-cup',) if left_cup else ('chakin','chasen')) or
            meta['tea_takes']['1006']['split']!='train' or meta['tea_takes']['1100']['split']!='test'):
        raise ValueError('Expected the independent tea episode transfer evaluation')
    dest = WORK/'dataset'
    dest.mkdir(exist_ok=False)
    with np.load(checked(parent/'dataset/windows.npz',meta['windows_sha256'])) as arc:
        data = dict(arc)
    data['split'][data['episodes']==1100] = 'train'
    np.savez_compressed(dest/'windows.npz',**data)
    for group in ('tea_takes','takes'):
        meta[group]['1100']['split'] = 'train'
    split = {s:np.unique(data['episodes'][data['split']==s]).tolist() for s in SPLITS}
    rows = {s:int(np.count_nonzero(data['split']==s)) for s in SPLITS}
    meta.update(split=split,rows=rows,evaluation_kind='heldout_episodes' if rows['test'] else 'training_replay',
                transfer_evaluation_sha256=digest(parent/'training.json'),
                transfer_dataset_sha256=training['dataset_sha256'],windows_sha256=digest(dest/'windows.npz'),
                preparer_sha256=digest(Path(__file__)))
    write(dest/'manifest.json',meta)
    if left_cup:
        copyfile(checked(parent/'initial.pt',meta['initial_sha256']),WORK/'initial.pt')
        return
    solver = TablePinocchioIK(np.eye(4),read(SOURCE/'library/profiles/sadocomplete.json')['ik'])
    write(WORK/'grasp-reference.json',alternate_grasp_reference(meta['tea_takes'],lambda q:solver.forward(q)[0]))
    if meta['target']=='chasen':
        copyfile(checked(parent/'chasen-mask.pt',meta['mask_sha256']),WORK/'chasen-mask.pt')
        copyfile(parent/'mask-training.json',WORK/'mask-training.json')


@torch.inference_mode()
def prepare(target):
    torch.set_num_threads(2)
    dest = WORK/'dataset'
    dest.mkdir(exist_ok=True)
    if (dest/'manifest.json').exists() or (WORK/'goal.pt').exists():
        raise FileExistsError('Use a fresh dataset directory')
    config = read(SOURCE/'library/profiles/sadocomplete.json')
    geometry = read(GEOMETRY)
    checked(Path('/reference/d435_mount.json'),geometry['mount_sha256'])
    mount = camera_mount(geometry,Path('/reference'))
    codec = Ros2CdrCodec()
    solver = TablePinocchioIK(np.eye(4),config['ik'])
    mask_path = WORK/'chasen-mask.pt' if target=='chasen' else Path('/sadocomplete/chakin-mask.pt')
    mask_sha = (read(WORK/'mask-training.json')['checkpoint_sha256'] if target=='chasen'
                else config['grasps']['chakin']['mask_sha256'])
    config['grasps'][target] = dict(policy='grasp_path',side='right',mask_sha256=mask_sha)
    masker = GraspMasks(None,{})
    masker.prepare(config,target,mask_path=mask_path)
    checked(Path('/encoder/policy.pt'),config['encoder_sha256'])
    visual, enc_cfg = load_umi_encoder(Path('/encoder'),'cuda')
    encode = wrist_mask_encoder(visual,enc_cfg,'right')
    # The reference event frames are verified against the compiled tea annotations.
    # In v0.2 the cloth was released once; evaluate only the second closure followed by lift.
    ref = config['reference']
    task = read(SOURCE/'library/tasks/sadocomplete.json')['teaching_events']['verified']
    annotations = read(checked(SOURCE/'library/annotations'/task['file'],task['sha256']))
    event, = [a for a in annotations['actions'] if a['action']=='grasp' and
              a['object']=={'chakin':'cloth','chasen':'whisk'}[target] and a['hand']=='right']
    start = event['reference']['start_frame']/ref['fps']
    grasp = event['event_frame']/ref['fps']
    test_start, test_motion, test_grasp = (122,133.3,138.3) if target=='chakin' else (146,147,164.7)
    takes = [(ref['session'],ref['episode'],1006,'train',start,start,grasp),
             ('sadoCompletev0.2',0,1100,'test',test_start,test_motion,test_grasp)]
    catch_times = {}
    if target=='chakin':
        catalog = read(Path('/chakin-path/manifest.json'))
        checked(RECORDINGS/'chakincatch/manifest.json',catalog['recording_manifest_sha256'])
        with np.load(checked(Path('/chakin-path/windows.npz'),catalog['windows_sha256'])) as archive:
            for split, ids in catalog['split'].items():
                for ep in ids:
                    catch_times[ep] = archive['timestamps_ns'][archive['episodes']==ep]
                    takes.append(('chakincatch',ep,2000+ep,split,0,0,None))
    chunks, receipts = [], {}
    for session,ep,eid,split,shot_s,approach_s,commit_s in takes:
        try:
            origin,frames,measured,record = read_grasp_take(RECORDINGS/session,ep,shot_s,None if commit_s is None else commit_s+.1,
                        config,'right',codec,lambda frame: localize_utensil(frame,mount,geometry['planning'],target))
        except NoTarget as exc:
            if session!='chakincatch':
                raise
            receipts[str(eid)] = dict(session=session,episode=ep,split=split,excluded=str(exc))
            continue
        joint_ns = np.array(sorted(measured))
        joints = np.stack([measured[t] for t in joint_ns])
        commit = int(joint_ns[-1]) if commit_s is None else origin+round(commit_s*1e9)
        q, good = aligned(np.array([commit]),joint_ns,joints)
        if not good[0]:
            raise ValueError('Missing joint interpolation at the grasp')
        goal = solver.forward(q[0])[0,:3,3]
        start_ns = max(record['depth_ns'],origin+round(approach_s*1e9))
        pairs = pairs_before(frames,start_ns,commit) if commit_s is not None else catch_times[ep]
        pairs = pairs[(pairs[:,0]>start_ns)&(pairs[:,1]<=commit)]
        stamps, inv = np.unique(pairs,return_inverse=True)
        q, good = aligned(stamps,joint_ns,joints)
        idx = inv.reshape(pairs.shape)
        poses = np.stack([solver.forward(row)[0] for row in q])
        keep = good[idx].all(axis=1) & (np.linalg.norm(poses[idx,:3,3]-goal,axis=2)<=.15).all(axis=1)
        pairs, palms = pairs[keep], poses[idx[keep]]
        if not len(pairs):
            raise ValueError(f'No local wrist pairs for {session}/{ep}')
        encoded = []
        visible_count = 0
        for pair in pairs:
            visible, packed = masker.segment(config,target,[(t,frames[t],None) for t in pair],eid)
            binary = torch.from_numpy(np.stack(unpack_grasp_masks(packed))[:,None]).cuda()
            encoded.append(encode(binary).cpu().numpy())
            visible_count += int(visible)
        chunks.append(window_data(f'{session}/{ep}',split,eid,pairs,palms,np.stack(encoded),goal,np.array(record['center_m'])))
        receipts[str(eid)] = dict(record,split=split,rows=len(pairs),visible_latest=visible_count,grasp_ns=commit,
                                  grasp_xyz_m=goal.tolist(),label='last measured right palm' if commit_s is None else 'measured palm at annotated closure')
        print(session,ep,split,len(pairs),visible_count,flush=True)
    data = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    splits = {s:np.unique(data['episodes'][data['split']==s]).tolist() for s in SPLITS}
    rows = {s:int(np.count_nonzero(data['split']==s)) for s in SPLITS}
    if (not rows['train'] or not rows['test'] or target=='chakin' and not rows['dev'] or
            sum(map(len,splits.values())) != len(set().union(*splits.values())) or len(set(data['keys']))!=len(data['keys']) or
            not all(np.isfinite(data[k]).all() for k in ('image','target','palms','fixed_object_root_m'))):
        raise ValueError('Invalid grasp dataset or overlapping episodes')
    np.savez_compressed(dest/'windows.npz',**data)
    reference = receipts['1006']
    write(dest/'manifest.json',dict(schema='kata-utensil-final-xyz-v1',target=target,landmark=DEPTH_LANDMARKS[target],
          observation_pose={'chakin':CHAKIN_IN_PALM,'chasen':CHASEN_IN_PALM}[target],action_target=FINAL_GRASP_XYZ,
          root_frame=config['ee_frame'],reference_center_m=reference['center_m'],reference_grasp_m=reference['grasp_xyz_m'],
          rows=rows,split=splits,tea_takes={k:receipts[k] for k in ('1006','1100')},takes=receipts,
          mask_sha256=mask_sha,encoder_sha256=config['encoder_sha256'],geometry_sha256=digest(GEOMETRY),
          detector_sha256=digest(SOURCE/'kata/utensil_depth.py'),preparer_sha256=digest(Path(__file__)),
          windows_sha256=digest(dest/'windows.npz')))


if __name__=='__main__':
    if sys.argv[1] in ('refit-utensil','refit-left-cup'):
        refit_for_deployment(left_cup=sys.argv[1]=='refit-left-cup')
    else:
        prepare(sys.argv[1])
