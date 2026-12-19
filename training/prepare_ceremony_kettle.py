"""Add measured left wrist pairs from the current kettle approach to YakanCatch."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from kata import taught
from kata.grasp_geometry import bowl_kinematics, grasp_window
from kata.grasp_observation import GraspMasks, pair_before
from kata.modules import read, write
from kata.recorded_grasps import checked, digest
from kata.tasks import TaskCatalog
from kata.trajectory.grasp_path import unpack_grasp_masks, wrist_mask_encoder
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder


@torch.inference_mode()
def prepare(parent, out):
    report = read(parent/'training.json')
    meta = read(checked(parent/'dataset/manifest.json', report['dataset_sha256']))
    if meta['schema'] != 'kata-yakancatch-only-final-xyz-v1' or meta['kinematics'] != bowl_kinematics():
        raise ValueError('Expected corrected YakanCatch-only parent')
    with np.load(checked(parent/'dataset/windows.npz', meta['windows_sha256'])) as archive:
        base = dict(archive)
    config = taught.grasp_profile(TaskCatalog(Path('/kata/library')).profile_config('sadocompletev2.3', 'sadocomplete'), 'live')
    spec = grasp_window(config, 'kettle', taught.ROOT)
    source = spec['measured_reference']
    if (source['session'], source['episode']) != ('CupAndYakan12_12', 2):
        raise ValueError('Expected episode 2 of the measured kettle approach')
    case = taught.arrays(spec['wrist_path'], spec['wrist_sha256'])
    begin, end = [taught.grasp_stamp(config, spec, spec[key]) for key in ('start_frame', 'grasp_frame')]
    depth = spec['recorded_depth']
    center, goal = np.asarray(spec['reference_object_xyz_m']), np.asarray(spec['grasp_xyz_m'])
    solver = TablePinocchioIK(np.eye(4), config['ik'])
    poses = np.stack([solver.forward(q)[1] for q in case['joints']])
    stamps = case['stamps']
    pairs = [pair for i in np.flatnonzero((stamps >= begin) & (stamps <= end))
             if (pair := pair_before(stamps, i)) and stamps[pair[0]] > depth['depth_ns']]
    indices = np.array(pairs)
    palms, times = poses[indices], stamps[indices]
    checked(Path('/encoder/policy.pt'), meta['encoder_sha256'])
    visual, settings = load_umi_encoder(Path('/encoder'), 'cuda')
    encode = wrist_mask_encoder(visual, settings, 'left')
    masks = GraspMasks(None, {})
    masks.prepare(config, 'kettle')
    offsets = case['offsets']
    image = []
    for pair in pairs:
        frames = [(int(stamps[i]), case['jpegs'][offsets[i]:offsets[i+1]].tobytes(), case['joints'][i]) for i in pair]
        _, packed = masks.segment(config, 'kettle', frames, source['session'])
        image.append(encode(torch.from_numpy(np.stack(unpack_grasp_masks(packed))[:, None]).cuda()).cpu().numpy())
    n = len(times)
    eid = 3002
    latest = palms[:, -1]
    chunk = dict(keys=np.array([f'CupAndYakan12_12/2/{t}' for t in times[:,1]]), episodes=np.full(n,eid),
                 split=np.repeat('train',n), timestamps_ns=times, palms=palms, image=np.stack(image),
                 tick=np.rint((times[:,1]-times[0,1])/1e8).astype(int),
                 target=np.einsum('ni,nij->nj',goal-latest[:,:3,3],latest[:,:3,:3]).astype(np.float32),
                 fixed_object_root_m=np.broadcast_to(center,(n,3)), goal_root_m=np.broadcast_to(goal,(n,3)))
    dest = out/'dataset'
    dest.mkdir()
    np.savez_compressed(dest/'windows.npz', **{k:np.concatenate([v,chunk[k]]) for k,v in base.items()})
    meta['split']['train'].append(eid)
    meta['rows']['train'] += n
    meta.update(schema='kata-yakancatch-ceremony-kettle-v1', parent_dataset_sha256=report['dataset_sha256'],
                baseline_checkpoint_sha256=report['checkpoint_sha256'], anchor='current ceremony body-to-palm offset',
                reference_grasp_m=goal.tolist(), reference_center_m=center.tolist(),
                tea_takes={str(eid):dict(session=source['session'], episode=2, split='train', rows=n,
                    grasp_ns=end, depth_ns=depth['depth_ns'], center_m=center.tolist(), grasp_xyz_m=goal.tolist(),
                    source_sha256=source['bundle_sha256'], wrist_sha256=spec['wrist_sha256'])},
                windows_sha256=digest(dest/'windows.npz'), preparer_sha256=digest(Path(__file__)))
    copyfile(checked(parent/'goal.pt', report['checkpoint_sha256']), out/'baseline.pt')
    write(dest/'manifest.json', meta)
    print(meta['rows'])


if __name__ == '__main__':
    torch.set_num_threads(2)
    prepare(Path('/kettle-run'), Path('/work'))
