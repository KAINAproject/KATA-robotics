"""Cache only the measured joints around chasen closure. No robot I/O."""
from pathlib import Path
import json
import numpy as np
from rosbags.rosbag2 import Reader
from kata.recorded_grasps import Ros2CdrCodec, checked, KAINA_POLICY_JOINT_NAMES
from tools.reference_ee_kinematics import ReferenceKinematics, EE_LINKS

root = Path('/recordings/chasenCatchReal')
meta = json.loads((root/'manifest.json').read_bytes())
pre = json.loads(Path('/source/runs/chasen-pregrasp/dataset/manifest.json').read_bytes())
assert meta['clean_shutdown'] and not meta['drops'] and not meta['drop_ranges']
assert list(KAINA_POLICY_JOINT_NAMES) == meta['robot']['policy_joint_names'] == pre['joint_order']
assert meta['session_id'] == pre['session']
fk, codec = ReferenceKinematics(), Ros2CdrCodec()
Path('joints').mkdir(exist_ok=True)
for row in pre['episodes']:
    folder = root/row['source']
    checked(next(folder.glob('*.mcap')), row['sha256'])
    t0 = row['end_ns']
    with Reader(folder) as bag:
        samples = [(t, codec.deserialize_joint_state(b,KAINA_POLICY_JOINT_NAMES)['joint_positions'])
                   for c,t,b in bag.messages([c for c in bag.connections if c.topic=='/joint_states'],
                                             start=t0-200000000,stop=t0+1400000000)]
    t,q = map(np.asarray,zip(*samples))
    assert np.isfinite(q).all() and (np.diff(t)>0).all() and t[0]<t0 and t[-1]>row['original_grip_ns']
    pose = fk.forward_transforms(q,EE_LINKS[0])
    print(row['episode'], len(q), np.diff(t).max()/1e6)
    np.savez(f"joints/{row['episode']}.npz",t=t,q=q,pose=pose)
