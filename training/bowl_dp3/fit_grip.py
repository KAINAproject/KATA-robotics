"""Fit Nadaraya-Watson regression. Select bandwidth by validation trajectory MAE."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from kata.trajectory.bowl_grip import predict

for side in ('right', 'left'):
    dataset = root/f'runs/bowl-dp3-{side}/dataset'
    rows = json.loads((dataset/'manifest.json').read_bytes())['episodes']
    data = np.load(side+'-features.npz')
    splits = {key: [] for key in ('train','validation','test')}
    for r in rows:
        if r['group'] != side+'-cup':
            continue
        ep = r['episode']
        d = np.load(f'{side}-{ep}.npz')
        ts = d['t']
        if ts[0] > 0 or ts[-1] < 1.5 or np.diff(ts)[(ts[:-1] < 1.5) & (ts[1:] > 0)].max() > .5:
            print('insufficient coverage', ep)
            continue
        target = np.stack([np.interp(np.arange(16)/10, ts, q) for q in d['q'].T], axis=1)
        assert np.isfinite(target).all()
        for action in data['pred'][data['ids']==ep]:
            splits[r['split']].append((action, target))
    features = np.stack([a[:4,9:].mean(0) for a,_ in splits['train']])
    trajectories = np.stack([y for _,y in splits['train']])
    def errors(split, bandwidth):
        return np.rad2deg(np.abs([predict(a, features, trajectories, bandwidth)-y for a,y in splits[split]]))
    bandwidth = min([.025,.05,.1,.2,.4], key=lambda b: errors('validation', b).mean())
    path = Path(side+'.npz')
    np.savez_compressed(path, features=features, trajectories=trajectories, bandwidth=bandwidth, sha256=data['sha256'])
    print(side, bandwidth, hashlib.sha256(path.read_bytes()).hexdigest(), str(data['sha256']))
    for split in splits:
        e = errors(split, bandwidth)
        print(split,len(e)//4, 'MAE deg', e.mean(), 'terminal', e[:,-1].mean())
