"""Rebuild the kettle wrist and closure poses from the measured joint streams."""
from pathlib import Path
from shutil import copyfile

import numpy as np
from rosbags.rosbag2 import Reader
from tools.reference_ee_kinematics import EE_LINKS, ReferenceKinematics

from kata.grasp_geometry import bowl_kinematics
from kata.modules import read, write
from kata.recorded_grasps import aligned, checked, digest
from kaina_policy.interfaces.kaina import KAINA_POLICY_JOINT_NAMES
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec


def prepare(parent, out):
    training = read(parent / 'training.json')
    meta = read(checked(parent / 'dataset/manifest.json', training['dataset_sha256']))
    if meta['schema'] != 'kata-kettle-body-yakancatch-final-xyz-v1':
        raise ValueError('Expected the kettle live-mask training set')
    dest = out / 'dataset'
    dest.mkdir()
    with np.load(checked(parent / 'dataset/windows.npz', meta['windows_sha256'])) as archive:
        data = dict(archive)
    codec = Ros2CdrCodec()
    fk = ReferenceKinematics()
    contract = bowl_kinematics()
    if contract['wrist_pitch_signs'] != dict(right=-1, left=1):
        raise ValueError('Expected corrected wrist pitch FK')
    takes = {**meta['episodes'], **meta['tea_takes'], **meta['yakancatch_takes']}
    for eid in np.unique(data['episodes']):
        row = takes[str(eid)]
        indices = np.flatnonzero(data['episodes'] == eid)
        wrist = data['timestamps_ns'][indices]
        folder = Path('/recordings') / row['session']
        seg, = [s for s in read(folder / 'manifest.json')['segments'] if s['sha256'] == row['mcap_sha256']]
        part = folder / seg['name']
        checked(next(part.glob('*.mcap')), seg['sha256'])
        with Reader(part) as bag:
            ch, = [c for c in bag.connections if c.topic == '/joint_states']
            stop = row.get('grasp_ns', seg['last_timestamp_ns']) + 100_000_000
            samples = [(t, codec.deserialize_joint_state(msg, KAINA_POLICY_JOINT_NAMES)['joint_positions'])
                       for _, t, msg in bag.messages([ch], start=int(wrist.min())-100_000_000, stop=stop)]
        times, joints = map(np.asarray, zip(*samples))
        grasp = row.get('grasp_ns', times[-1])
        joint_clock = wrist.ravel()
        if row['session'] == 'yakancatch':
            # The original synchronized index holds the first joint sample for
            # exposures up to 25 ms before it. Keep that same measured pairing.
            if joint_clock.min() < times[0] - 25_000_000 or joint_clock.max() > times[-1]:
                raise ValueError(f'Wrist exposure outside the recorded interval in {eid}')
            joint_clock = np.maximum(joint_clock, times[0])
        q, ok = aligned(np.r_[joint_clock, grasp], times, joints)
        if not ok.all():
            raise ValueError(f'Missing joint sample in {eid}')
        poses = fk.forward_transforms(q, EE_LINKS[1])
        palms = poses[:-1].reshape(-1, 2, 4, 4)
        goal = poses[-1, :3, 3]
        data['palms'][indices] = palms
        data['goal_root_m'][indices] = goal
        latest = palms[:, -1]
        data['target'][indices] = np.einsum('ni,nij->nj', goal-latest[:, :3, 3], latest[:, :3, :3])
        row.update(grasp_ns=int(grasp), grasp_xyz_m=goal.tolist())
        print(row['session'], eid, len(indices), flush=True)
    np.savez_compressed(dest/'windows.npz', **data)
    meta.update(reference_grasp_m=meta['tea_takes']['1006']['grasp_xyz_m'], kinematics=contract,
                parent_dataset_sha256=training['dataset_sha256'], baseline_checkpoint_sha256=training['checkpoint_sha256'],
                preparer_sha256=digest(Path(__file__)), windows_sha256=digest(dest/'windows.npz'))
    copyfile(checked(parent/'goal.pt', training['checkpoint_sha256']), out/'baseline.pt')
    write(dest/'manifest.json', meta)


if __name__ == '__main__':
    prepare(Path('/kettle-run'), Path('/work'))
