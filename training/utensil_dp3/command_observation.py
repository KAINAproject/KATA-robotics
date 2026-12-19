"""Recover the last unoccluded-by-closing-motion D435 observation in each chasen demo."""
from pathlib import Path
import json
import numpy as np
from rosbags.rosbag2 import Reader
from kata.recorded_grasps import checked

old = Path('/source/runs/chasen-closure')
root = Path('/recordings/chasenCatchReal')
meta = json.loads((old/'dataset/manifest.json').read_bytes())
raw = json.loads((root/'manifest.json').read_bytes())
assert raw['session_id']==meta['session'] and not raw['drops'] and not raw['drop_ranges']
assert raw['robot']['policy_joint_names']==meta['joint_order']
from kata.recorded_grasps import Ros2CdrCodec
codec = Ros2CdrCodec()
out=Path('observations')
out.mkdir(exist_ok=True)
for r in meta['episodes']:
    ep=r['episode']
    folder=root/r['source']
    checked(next(folder.glob('*.mcap')),r['mcap_sha256'])
    trace=np.load(old/f'tracking/{ep}.npz')
    t=trace['cst'][:,0]
    hand=trace['command'][:,[13,14,16]]
    base=np.median(hand[t<r['start_ns']-400000000],0)
    moving=(hand-base>.08).any(1)
    k=next(i for i in np.flatnonzero(moving) if moving[i:np.searchsorted(t,t[i]+20000000)+1].all())
    onset=int(t[k])
    with Reader(folder) as bag:
        hits=[(c,ts,b) for c,ts,b in bag.messages([c for c in bag.connections if c.topic=='/camera/center/depth/image_raw'],
              start=onset-150000000,stop=onset) if ts < onset]
    c,stamp,b=hits[-1]
    a=codec.typestore.deserialize_cdr(b,c.msgtype)
    assert not a.is_bigendian and a.encoding.lower() in ('16uc1','mono16')
    depth=np.ndarray((a.height,a.width),'<u2',a.data,strides=(a.step,2))[::2,::2].copy()
    print(ep,'ms before close',round((onset-stamp)*1e-6,2),'shift ms',round((stamp-r['start_ns'])*1e-6,2))
    np.savez(out/f'{ep}.npz',stamp=stamp,onset=onset,depth=depth)
