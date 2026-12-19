"""Build bilateral bowl DP3 sequences from registered depth and measured joints."""
import policies.reference_replay as replay
replay.__path__.append('/source/compat/replay')
import json,os
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from rosbags.rosbag2 import Reader
from kata.recorded_grasps import Ros2CdrCodec, aligned, checked, digest, KAINA_POLICY_JOINT_NAMES
from kata.operator_observation import camera_mount, depth_rays
from tools.reference_ee_kinematics import ReferenceKinematics, EE_LINKS
from kata.chasen_dp3 import observe
src=Path('/source')
read=lambda p:json.loads(p.read_bytes())
mount=camera_mount(read(src/'library/cup-grasp-d435.json'),Path('/reference'))
axes=np.array(read(src/'assets/reference/reference.json')['anchors']['table'])[:3,:3]
fk=ReferenceKinematics()
codec=Ros2CdrCodec()
def build(job):
    ep,group,key,r=job
    side=int(group.startswith('left'))
    finger=26 if side else 7
    root=Path('/recordings')/r['session']
    if 'source_mcap' in r:
        folder=src/'runs'/r['session']/'teaching'
        with Reader(folder) as bag:
            ch,t,b=next(bag.messages([x for x in bag.connections if x.topic=='/kaina/camera/frame_metadata'],start=r['depth_ns'],stop=r['depth_ns']+1))
            info=json.loads(codec.typestore.deserialize_cdr(b,ch.msgtype).data)
            assert info['camera']=='d435'
        r['mcaps']=[r['mcap_sha256']]
        cal=info['calibration']
        cal.update(depth_scale=info['depth_scale'],recorded_depth_alignment='color')
        meta=dict(robot=dict(policy_joint_names=list(KAINA_POLICY_JOINT_NAMES)),cameras=dict(d435=dict(calibration=cal)),segments=[dict(name=str(folder),episode_index=r['episode'],sha256=r['mcap_sha256'])])
    else:
        meta=read(root/'manifest.json')
    assert meta['robot']['policy_joint_names']==list(KAINA_POLICY_JOINT_NAMES)
    cal=meta['cameras']['d435']['calibration']
    assert cal['recorded_depth_alignment']=='color'
    rays=depth_rays(cal,stride=2).astype('f')@mount[:3,:3].astype('f').T*cal['depth_scale']
    c=np.array(r['center_m'])
    cam=mount[:3,3]-c
    roi=np.linalg.norm(np.cross(rays/np.linalg.norm(rays,axis=2,keepdims=True),cam),axis=2)<.101
    ray=rays[roi]
    j={};d={}
    start,end=r['depth_ns'],r['grasp_ns']
    for s in meta['segments']:
        if s['episode_index']!=r['episode'] or s['sha256'] not in r['mcaps']:continue
        folder=root/s['name']
        checked(next(folder.glob('*.mcap')),s['sha256'])
        with Reader(folder) as bag:
            for ch,t,b in bag.messages([x for x in bag.connections if x.topic in ('/joint_states','/camera/center/depth/image_raw')],start=start-500000000,stop=end+500000001):
                if ch.topic=='/joint_states':
                    j[t]=codec.deserialize_joint_state(b,KAINA_POLICY_JOINT_NAMES)['joint_positions']
                elif start<=t<=end and (not d or t-max(d)>80000000):
                    a=codec.typestore.deserialize_cdr(b,ch.msgtype)
                    z=np.ndarray((a.height,a.width),'<u2',a.data,strides=(a.step,2))[::2,::2][roi]
                    p=ray*z[:,None]+cam
                    p=p[np.sum(p*p,axis=1)<=.1**2]@axes
                    d[t]=p[p[:,2]>-.026]
    assert min(d)==start
    t=np.array(sorted(d))
    jt=np.array(sorted(j))
    jq=np.array([j[k] for k in jt])
    q,ok=aligned(t,jt,jq)
    hi=np.searchsorted(jt,t).clip(1,len(jt)-1)
    ok |= (t>=jt[0]) & (t<=jt[-1]) & (jt[hi]-jt[hi-1]<=r.get('max_joint_bracket_ms',50)*1000000)
    ok[0]=True  # fixed reference uses depth alone
    ok[-1]=True  # terminal target uses annotated grasp joints, never an observation

    assert ok.any(), (len(t),len(j),np.diff(sorted(j)).max())
    t,q=t[ok],q[ok]
    q[-1]=r["grasp_q"]
    T=fk.forward_transforms(q,EE_LINKS[side])
    check=fk.forward_transforms(np.array([r['grasp_q']]),EE_LINKS[side])[0,:3,3]
    np.testing.assert_allclose(check,r['grasp_xyz_m'],atol=.00001)
    rng=np.random.default_rng(ep)
    clouds=[];counts=[]
    for stamp,pose in zip(t,T):
        p=d[stamp]
        palm=(p@axes.T+c-pose[:3,3])@pose[:3,:3]
        hand=(palm[:,0]>-.193)&(palm[:,0]<.023)&(abs(palm[:,1])<.083)&(abs(palm[:,2])<.079)
        cloud,_,count=observe(p,~hand,rng)
        clouds.append(cloud);counts.append(count)
    first=max(1,next(i for i,x in enumerate(counts) if x[1]>=16))
    gaps=np.flatnonzero(np.diff(t) > 220000000)
    if len(gaps): first=max(first,int(gaps[-1])+1)
    ix=np.r_[0,first:len(t)]
    rot=axes.T@T[ix,:3,:3]
    action=np.c_[(T[ix,:3,3]-c)@axes,rot[:,:,0],rot[:,:,1],q[ix,finger:finger+12]].astype('f')
    pairs=np.array([[0,i] for i in range(1,len(ix)-1)])
    assert np.isfinite(action).all()
    if len(pairs)<4:return None
    t[-1]=end
    path=Path(f'dataset/{ep}.npz')
    np.savez(path,point_cloud=np.stack(clouds)[ix].astype('f'),q=q[ix],action=action,pairs=pairs,origin=c,axes=axes,timestamp_ns=t[ix],counts=np.array(counts)[ix])
    print(ep,group,len(pairs),round(np.linalg.norm(check-T[-1,:3,3])*1000,1),flush=True)
    return dict(episode=ep,group=group,side=side,key=key,session=r['session'],recording=r['episode'],mcaps=r['mcaps'],split={'dev':'validation'}.get(r['split'],r['split']),samples=len(pairs),sha256=digest(path),grasp_ns=end)
if __name__=='__main__':
    jobs=[];sources={}
    for group in ['flat-tea-bowl','tall-tea-bowl','right-cup','left-cup','left-bowl-approach']:
        path=src/'assets/training-results/bowl-wrist-pitch-20261214'/group/'dataset/manifest.json'
        sources[group]=digest(path)
        m=read(path)
        for split,keys in m['split'].items():
            for k in keys:
                r=m['takes'][str(k)]
                assert r['split']==split
                jobs.append((len(jobs),group,k,r))
    splitmap={}
    for *_,r in jobs:
        assert splitmap.setdefault((r['session'],r['episode']),r['split'])==r['split']
    with Pool(5) as pool: rows=pool.map(build,jobs,chunksize=1)
    excluded=[i for i,r in enumerate(rows) if r is None]
    excluded=[dict(episode=i,group=jobs[i][1],key=jobs[i][2],split=jobs[i][3]['split'],reason='fewer than four contiguous observations after hand entry') for i in excluded]
    rows=[r for r in rows if r]
    Path('dataset/manifest.json').write_text(json.dumps(dict(episodes=rows,excluded=excluded,joint_order=list(KAINA_POLICY_JOINT_NAMES),left_fingers=list(KAINA_POLICY_JOINT_NAMES[26:]),sources=sources,git=os.environ['SOURCE_GIT'],image=os.environ['IMAGE_ID'],build=digest(Path(__file__)),action=['x','y','z','R00','R10','R20','R01','R11','R21']+list(KAINA_POLICY_JOINT_NAMES[7:19])),indent=2))
