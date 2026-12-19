import policies.reference_replay as replay
replay.__path__.append("/source/compat/replay")
from pathlib import Path
import json
import numpy as np
from rosbags.rosbag2 import Reader
from kata.recorded_grasps import Ros2CdrCodec, aligned, checked, KAINA_POLICY_JOINT_NAMES
from kata.operator_observation import camera_mount, depth_rays
from kata.utensil_depth import localize_utensil, NoTarget
from tools.reference_ee_kinematics import ReferenceKinematics, EE_LINKS
from multiprocessing import Pool

import sys
from policies.reference_replay.pick_place_vision import localize_depth_kettle
kettle = '--kettle' in sys.argv
target = 'caddy' if '--caddy' in sys.argv else 'chakin' if '--chakin' in sys.argv else 'kettle' if kettle else 'chasen'
root=Path('/recordings')/dict(chakin='ChakinCatchReal',caddy='NatsumeCatchReal',kettle='yakanCatchReal',chasen='chasenCatchReal')[target]
read=lambda p:json.loads(p.read_bytes())
m=read(root/'manifest.json')
cal=m['cameras']['d435']['calibration']
geo=read(Path('/source/library')/('kettle-grasp-d435.json' if kettle else 'utensil-grasp-d435.json'))
if target == 'caddy':
    import cv2
    from kata.utensil_depth import localize_caddy
    geo=read(Path('/source/library/cup-grasp-d435.json'))
    bundle=Path('/source/library/references/sadocomplete-caddy')
    rule=read(bundle/'manifest.json')
    templates=[cv2.imread(str(checked(bundle/v['file'],v['sha256'])),0) for v in rule['templates']]
checked(Path('/reference/d435_mount.json'),geo['mount_sha256'])
mount=camera_mount(geo,Path('/reference'))
fk=ReferenceKinematics()
codec=Ros2CdrCodec()
assert m['clean_shutdown'] and not m['drops'] and not m['drop_ranges']
assert list(KAINA_POLICY_JOINT_NAMES)==m['robot']['policy_joint_names']
rays=depth_rays(cal,stride=2).astype('f')@mount[:3,:3].astype('f').T
np.savez('geometry.npz',rays=rays,mount=mount,scale=cal['depth_scale'])
def extract(s):
    ep=s['episode_index']
    folder=root/s['name']
    checked(next(folder.glob('*.mcap')),s['sha256'])
    j,d,centers=[],[],[]
    rgb=None
    with Reader(folder) as bag:
        for c,t,b in bag.messages([c for c in bag.connections if c.topic in ('/joint_states','/camera/center/depth/image_raw','/camera/center/rgb')]):
            if c.topic=='/camera/center/rgb':
                if len(d)<24 and target in ('chakin','caddy'):
                    rgb=bytes(codec.deserialize_compressed_image(b)['data'])
            elif c.topic=='/joint_states':
                j.append((t,codec.deserialize_joint_state(b,KAINA_POLICY_JOINT_NAMES)['joint_positions']))
            elif not d or t-d[-1][0]>80000000:
                a=codec.typestore.deserialize_cdr(b,c.msgtype)
                assert not a.is_bigendian and a.encoding.lower() in ('16uc1','mono16')
                frame=dict(width=a.width,height=a.height,depth_stride=a.step,depth_z16=a.data,calibration=cal,depth_scale=cal['depth_scale'])
                if target in ("chakin","caddy") and len(centers)>=3:
                    rgb=None
                if len(d)<(24 if target in ('chakin','caddy') else 5) and (target in ('kettle','chasen') or rgb):
                    try:
                        if rgb: frame['color']=rgb
                        if target=='caddy':
                            center,quality=localize_caddy(frame,mount,geo['planning'],rule,templates)
                        else:
                            center,quality=localize_depth_kettle(frame,mount,geo["planning"]) if kettle else localize_utensil(frame,mount,geo['planning'],target)
                        centers.append((t,center,quality['table_plane']))
                    except NoTarget: pass
                d.append((t,np.ndarray((a.height,a.width),'<u2',a.data,strides=(a.step,2))[::2,::2].copy()))
    t,z=zip(*d)
    jt,q=zip(*j)
    q,ok=aligned(np.array(t),np.array(jt),np.array(q))
    if not ok[1:-1].all():
        print("unaligned",ep,np.flatnonzero(~ok),len(ok),np.max(np.diff(jt)))
        assert target!='chasen'
    q=q[ok]
    pose=fk.forward_transforms(q,EE_LINKS[int(kettle)])
    if not any(row[0]>=np.array(t)[ok][0] for row in centers):
        print("Missing anchor",ep); return
    rt,center,plane=next(row for row in centers if row[0]>=np.array(t)[ok][0])
    print(ep,rt-np.array(t)[ok][0],center,plane if ep==0 else '')
    np.savez(f'cache/{ep}.npz',t=np.array(t)[ok],z=np.array(z)[ok],q=q,pose=pose,ref_ns=rt,center=center,normal=plane["normal"],offset=plane["plane_offset"])
if __name__=='__main__':
    assert len(set(s['episode_index'] for s in m['segments']))==len(m['segments'])
    with Pool(4) as pool: pool.map(extract,[s for s in m['segments'] if not Path('cache',str(s['episode_index'])+'.npz').exists()])
