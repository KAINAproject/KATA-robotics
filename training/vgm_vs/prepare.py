"""Restore original wrist RGB and corrected EE FK for the recorded KATA grasp splits."""
import json
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
from rosbags.rosbag2 import Reader
from kata.recorded_grasps import Ros2CdrCodec, aligned, checked, digest, KAINA_POLICY_JOINT_NAMES
from tools.reference_ee_kinematics import ReferenceKinematics, EE_LINKS

ROOT = Path('/source/assets/training-results')
BOWL = 'bowl-wrist-pitch-20261214/'
SOURCES = {
    'chasen': 'sadocomplete-chasen-final-20261210',
    'pickup-chasen': 'pickup-chasen-20261213',
    'chakin': 'sadocomplete-chakin-final-20261210',
    'kettle': 'kettle-corrected-ee-20261214',
    **{name:BOWL+name for name in ('right-cup','left-cup','tall-tea-bowl','flat-tea-bowl','left-bowl-approach')},
}
D = Path('dataset')
read = lambda path: json.loads(path.read_bytes())


def segments(row):
    if 'source_mcap' in row:
        return [(Path('/source/runs')/row['source_mcap'],row['mcap_sha256'])]
    folder = Path('/recordings')/row['session']
    hashes = row.get('mcaps') or [row['mcap_sha256']]
    segs = read(folder/'manifest.json')['segments']
    paths = [(next((folder/s['name']).glob('*.mcap')),s['sha256']) for s in segs if s['sha256'] in hashes]
    if len(paths)!=len(hashes):
        raise ValueError((row['session'],hashes))
    return paths


@lru_cache(None)
def verify(path,sha):
    checked(path,sha)


def episode(row,stamps,side,codec,fk,recorded_q):
    wrist = '/camera/wrist/'+side+'/rgb'
    goal = row['grasp_ns']
    times = np.r_[stamps,goal]
    start, end = int(times.min())-100000000,int(times.max())+100000001
    joints, images = {}, {}
    wanted=set(stamps)
    for path,sha in segments(row):
        verify(path,sha)
        with Reader(path.parent) as bag:
            channels = [c for c in bag.connections if c.topic in (wrist,'/joint_states')]
            for c,t,b in bag.messages(channels,start=start,stop=end):
                if c.topic==wrist:
                    if t in wanted:
                        images[t]=codec.deserialize_compressed_image(b)['data']
                else:
                    joints[t]=codec.deserialize_joint_state(b,KAINA_POLICY_JOINT_NAMES)['joint_positions']
    if images.keys()!=wanted:
        raise ValueError(('missing wrist',row['session'],len(wanted-images.keys())))
    clock=np.array(sorted(joints))
    q,ok=aligned(times,clock,np.stack([joints[t] for t in clock]))
    if recorded_q is not None:
        q=np.vstack([recorded_q,row['grasp_q']])
    elif not ok.all():
        raise ValueError(('missing state',row['session'],times[~ok]))
    poses=fk.forward_transforms(q,EE_LINKS[int(side=='left')])
    rgb=[]
    for t in stamps:
        frame=cv2.imdecode(np.frombuffer(images[t],np.uint8),cv2.IMREAD_COLOR)
        rgb.append(cv2.resize(frame,(512,288),interpolation=cv2.INTER_AREA)[:,:,::-1])
    return dict(rgb=np.stack(rgb),stamp=stamps,q=q[:-1],palm=poses[:-1],goal=poses[-1],goal_q=q[-1])


def main():
    D.mkdir(exist_ok=True)
    fk, codec=ReferenceKinematics(), Ros2CdrCodec()
    cv2.setNumThreads(1)
    splits, sources, clips, excluded = {}, {}, [], []
    for name,src in SOURCES.items():
        base=ROOT/src/'dataset'
        meta=read(base/'manifest.json')
        sha=digest(base/'manifest.json')
        side=meta.get('side','left' if name=='kettle' else 'right')
        assert meta['root_frame']=='R_shoulder_pitch_v4.0'
        sources[name]=dict(path=src,sha256=sha,split=meta['split'],rows=meta['rows'])
        takes={k:v for key in ['episodes','tea_takes','yakancatch_takes','takes'] for k,v in meta.get(key,{}).items()}
        with np.load(checked(base/'windows.npz',meta['windows_sha256'])) as z:
            ep,sp,stamp=z['episodes'],z['split'],z['timestamps_ns'][:,-1]
            recorded_q=z['joints'][:,-1] if 'joints' in z else None
        refs={}
        for split in ('train','dev','test'):
            ids=sorted(meta['split'][split],key=lambda e:e!=1006)
            assert sorted(ids)==np.unique(ep[sp==split]).tolist() and (sp==split).sum()==meta['rows'][split]
            for eid in ids:
                row=takes[str(eid)]
                k=(row['session'],row['episode'])
                assert splits.setdefault(k,split)==split==row['split']
                key=f'{name}-{eid}'
                idx=np.flatnonzero(ep==eid)
                ts=stamp[idx]
                assert (sp[idx]==split).all() and (np.diff(ts)>0).all()
                if row.get('wrist_source','').startswith('missing view'):
                    if split!='dev':
                        raise ValueError('Missing evaluation or training RGB')
                    excluded.append(dict(key=key,split=split,count=len(idx),reason=row['wrist_source']))
                    continue
                group='ceremony'  if row['session'].startswith('sadoComplete') else 'pickup'
                if split=='train':
                    refs.setdefault(group,key)
                ref=refs.get(group,refs.get('ceremony'))
                path=D/(key+'.npz')
                if not path.exists():
                    data=episode(row,ts,side,codec,fk,None if recorded_q is None else recorded_q[idx])
                    np.savez(path,**data,source=sha)
                with np.load(path) as d:
                    np.testing.assert_array_equal(ts,d['stamp'])
                    assert str(d['source'])==sha
                    delta=float(np.linalg.norm(d['goal'][:3,3]-row['grasp_xyz_m'])*1000)
                    if 'kinematics' in meta and delta>.1:
                        raise ValueError((key,delta))
                item=dict(key=key,source=name,side=side,session=k[0],episode=k[1],id=eid,
                          split=split,ref=ref,count=len(idx),grasp_ns=row['grasp_ns'],fk_change_mm=delta,
                          segments=[(str(p),s) for p,s in segments(row)],sha256=digest(path))
                clips.append(item)
                print(key,split,len(idx),ref,round(delta,3))
        (D/(name+'.json')).write_text(json.dumps([c for c in clips if c['source']==name],indent=2))
    (D/'manifest.json').write_text(json.dumps(dict(schema='kata-wrist-vgm-v1',root='R_shoulder_pitch_v4.0',
        joint_order=list(KAINA_POLICY_JOINT_NAMES),sources=sources,clips=clips,excluded=excluded),indent=2))


if __name__=='__main__':
    main()
