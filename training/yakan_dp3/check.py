"""Replay D435 stride-two sensor samples through the live kettle crop and gate."""
from pathlib import Path
import json
import numpy as np
from kata.chasen_dp3 import sphere,object_frame,crop,MIN_HAND_POINTS
from kata.kettle_dp3 import handle_frame,kettle_crop
from kata.operator_observation import camera_mount
from policies.reference_replay.pick_place_vision import localize_depth_kettle
m=json.load(open('/data/dataset/manifest.json'))
g=json.load(open('/kata/library/kettle-grasp-d435.json'))
mount=camera_mount(g,Path('/reference'))
cal=m['camera']['calibration']
for row in m['episodes']:
    ep=row['episode']
    a=np.load('/data/cache/%d.npz'%ep)
    d=np.load('/data/dataset/%d.npz'%ep)
    z=a['z']
    selected=d['source_index']
    for i in range(selected[0],selected[1]+1):
        depth=z[i].repeat(2,0).repeat(2,1)
        h,w=depth.shape
        frame=dict(width=w,height=h,depth_z16=depth.tobytes(),depth_stride=w*2,depth_scale=cal['depth_scale'],calibration=cal)
        if i==selected[0]:
            c,quality=localize_depth_kettle(frame,mount,g['planning'],reference_center=[.52834,.24173,-.39977])
            R,floor=object_frame(c,quality['table_plane'])
            np.testing.assert_allclose(c,d['origin'],atol=1e-5)
            handle,reference=handle_frame(sphere(frame,mount,c,.24),c,R)
            np.testing.assert_allclose(handle,d['handle'],atol=1e-5)
        xyz=c+R@handle
        pose=a['pose'][i]
        if np.linalg.norm(pose[:3,3]-xyz)>.125:
            assert i<selected[1]
            continue
        _,mask=kettle_crop(sphere(frame,mount,xyz),c,R,pose,handle,reference)
        assert ((~mask).sum()>=MIN_HAND_POINTS)==(i==selected[1]),(ep,i,(~mask).sum())
print('matched',len(m['episodes']),'references and entry frames')
