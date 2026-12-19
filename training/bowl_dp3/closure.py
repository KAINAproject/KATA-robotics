"""Fit a per-hand kernel regression from frozen DP3 outputs to full grasps."""
import json
from pathlib import Path
import numpy as np
from rosbags.rosbag2 import Reader
from kata.recorded_grasps import Ros2CdrCodec, KAINA_POLICY_JOINT_NAMES, checked

codec = Ros2CdrCodec()
for side, col in [('right', 7), ('left', 26)]:
    run = Path('/source/runs/bowl-dp3-' + side)
    episodes = json.loads((run/'dataset/manifest.json').read_bytes())['episodes']
    for r in episodes:
        if r['group'] != side + '-cup':
            continue
        root = Path('/recordings') / r['session']
        t = r['grasp_ns']
        samples = {}
        for s in json.loads((root/'manifest.json').read_bytes())['segments']:
            if s['episode_index'] != r['recording'] or s['sha256'] not in r['mcaps']:
                continue
            folder = root/s['name']
            checked(next(folder.glob('*.mcap')), s['sha256'])
            with Reader(folder) as bag:
                for ch, stamp, b in bag.messages([x for x in bag.connections if x.topic == '/joint_states'],
                                                  start=t-1500000000, stop=t+2500000000):
                    samples[(stamp-t)/1e9] = codec.deserialize_joint_state(b,KAINA_POLICY_JOINT_NAMES)['joint_positions'][col:col+12]
        if samples:
            ts = sorted(samples)
            q = np.array([samples[x] for x in ts])
            np.savez(f"{side}-{r['episode']}.npz", t=ts, q=q)
            print(side,r['episode'],len(ts),ts[-1],q[np.searchsorted(ts,1).clip(0,len(ts)-1)].round(2))
