"""Run from the extraction directory. Each sample references two clouds and a future action suffix."""
import json, hashlib
from pathlib import Path
import numpy as np


repo=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(repo))
from kata.chasen_dp3 import MIN_HAND_POINTS, utensil_crop, observe
name=sys.argv[1]
session={'chakin':'ChakinCatchReal','caddy':'NatsumeCatchReal'}[name]
source=repo.parent/'kaina-policy-platform/data/recordings'/session/'manifest.json'
m=json.loads(source.read_bytes())
g=np.load('geometry.npz')
rays=g['rays']*np.float32(g['scale'])
cam=g['mount'][:3,3].astype('f')
out=Path('dataset')
out.mkdir(exist_ok=True)
ids=np.random.default_rng(42).permutation(sorted(s['episode_index'] for s in m['segments'])).tolist()
rows=[]
for s in m['segments']:
    ep=s['episode_index']
    if not Path(f'cache/{ep}.npz').exists(): continue
    a=np.load(f'cache/{ep}.npz')
    q,t,T,z=a['q'],a['t'],a['pose'],a['z']
    ref=int(np.searchsorted(t,a['ref_ns']))
    near=np.linalg.norm(T[:,:3,3]-a['center'],axis=1)<.16
    closed=near & ((q[:,17]>.85) & (q[:,13]+q[:,14]>.65) if name=='chakin' else q[:,14]>1.25)
    ends=np.flatnonzero(closed[:-2]&closed[1:-1]&closed[2:])
    if not len(ends):
        print('no closure', ep);continue
    end=int(ends[0])+2
    reference=None
    ix=np.arange(ref,end+1)
    c=a['center']
    n=a['normal']/np.linalg.norm(a['normal'])
    y=np.cross(n,[1,0,0]); y/=np.linalg.norm(y)
    R=np.column_stack((np.cross(y,n),y,n))
    floor=-float(c@n+a['offset'])
    rng=np.random.default_rng(ep)
    clouds=[]; labels=[]; counts=[]
    # Restrict computation to rays intersecting the sphere before projecting depth.
    unit=rays/np.linalg.norm(rays,axis=2,keepdims=True)
    roi=np.linalg.norm(np.cross(unit,c-cam),axis=2)<.101
    ray=rays[roi]
    for i in ix:
        depth=z[i][roi]
        p=ray*depth[:,None]+cam
        pts,whisk,reference=utensil_crop(p[depth>0],c,R,floor,T[i],name,reference)
        cloud,label,count=observe(pts,whisk,rng)
        if cloud is None: break
        clouds.append(cloud); labels.append(label); counts.append(count)
    if len(counts)!=len(ix) or counts[0][0]<470:
        print('sparse',ep,counts[:1]);continue
    missing=np.flatnonzero(np.array(counts)[:,1]<MIN_HAND_POINTS)
    first=int(missing[-1]+1)
    if first>=len(ix)-1:
        print('no hand',ep);continue
    assert 0 < first < len(ix)-1 and min(h for _,h in counts[first:])>=MIN_HAND_POINTS
    start=int(ix[first])
    before=counts[first-1][1]
    retain=np.r_[0,first:len(ix)]
    ix=ix[retain]
    clouds,labels,counts=[np.asarray(x)[retain] for x in (clouds,labels,counts)]
    pos=(T[ix,:3,3]-c)@R
    rot=R.T@T[ix,:3,:3]
    action=np.c_[pos,rot[:,:,0],rot[:,:,1],q[ix,7:19]].astype('f')
    cloud=np.array(clouds,'f')
    assert np.linalg.norm(cloud,axis=-1).max()<=.10000001
    assert np.isfinite(action).all() and np.isfinite(cloud).all() and np.all(np.diff(t[ix])>0)
    first=int(np.searchsorted(ix,start))
    pairs=np.array([[0,i] for i in range(first,len(ix)-1)])
    np.savez(out/f'{ep}.npz',point_cloud=cloud,object_region=labels,action=action,pairs=pairs,
             timestamp_ns=t[ix],q=q[ix],origin=c,axes=R,counts=counts,source_index=ix)
    row=dict(episode=ep,split='train' if ids.index(ep)<20 else 'validation' if ids.index(ep)<25 else 'test',
             success=None,source=s['name'],sha256=s['sha256'],reference_ns=int(t[ref]),start_ns=int(t[start]),
             end_ns=int(t[end]),samples=len(pairs),initial_counts=counts[0].tolist(),previous_hand_points=int(before),start_hand_points=int(counts[1,1]),min_points=int(np.sum(counts,1).min()))
    print(ep,start,end,counts[0],row['min_points'],flush=True)
    rows.append(row)
manifest=dict(crop_radius_m=.1,table_clearance_m=.009 if name=='chakin' else .014,min_hand_points=MIN_HAND_POINTS,version=3,session=m['session_id'],source=str(source),clock=m['clock'],camera=m['cameras']['d435'],
              target=name,task=f'Approach and grasp {name} with right hand',joint_order=m['robot']['policy_joint_names'],
              action=['x_m','y_m','z_m','R00','R10','R20','R01','R11','R21']+m['robot']['policy_joint_names'][7:19],
              frame='(robot_xyz - origin) @ axes; tabletop normal Z, projected robot X',episodes=rows,
              hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,repo/'library'/('utensil-grasp-d435.json' if name=='chakin' else 'cup-grasp-d435.json'),repo/'assets/reference/d435_mount.json',repo/'assets/reference/KAINA_metal_v4.urdf',Path(__file__),repo/'training/chasen_dp3/extract.py',repo/'kata/chasen_dp3.py')})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
