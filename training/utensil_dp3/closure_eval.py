"""One shot from the final open observation. No future visual inputs or rollout feedback."""
from closure_data import ROOT, RUN, GRID, digest, style, plt
from closure_geometry import Arm, MESHES
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import json

def rotation(x):
    u=x[...,3:6]
    u=u/np.linalg.norm(u,axis=-1,keepdims=True)
    w=np.cross(u,x[...,6:9])
    w=w/np.linalg.norm(w,axis=-1,keepdims=True)
    return np.stack([u,np.cross(w,u),w],-1)

def errors(a,b):
    mm=np.linalg.norm(a[...,:3]-b[...,:3],axis=-1)*1000
    mat=rotation(a)@rotation(b).swapaxes(-1,-2)
    deg=np.degrees(Rotation.from_matrix(mat.reshape(-1,3,3)).magnitude()).reshape(mm.shape)
    finger=np.degrees(np.abs(a[...,9:]-b[...,9:])).mean(-1)
    return np.stack([mm,deg,finger],-1)

def metric(y,p):
    e=errors(y,p)
    return dict(mean=e.mean((0,1)).tolist(),end=e[:,-1].mean(0).tolist(),
                per_episode=e.mean(1).tolist(),per_end=e[:,-1].tolist(),p95=np.percentile(e,95,axis=(0,1)).tolist(),
                finger_mae_deg=np.rad2deg(abs(y[...,9:]-p[...,9:])).mean((0,1)).tolist())

def start(d):
    return np.r_[[0,0,0,1,0,0,0,1,0],d['base'][9:]]
def timed(data,a,dt):
    y=[]
    for d,path in zip(data,a):
        true_dt=(d['timestamp_ns'][-1]-d['timestamp_ns'][0])*1e-9
        vals=np.vstack([start(d),path])
        y.append(np.stack([np.interp(GRID[1:]*true_dt,GRID*dt,col) for col in vals.T],axis=1))
    return np.stack(y)

def stats(x):
    x=np.array(x)
    return dict(mean=float(x.mean()),rms=float(np.sqrt((x**2).mean())),max=float(x.max()),
                **{f'p{k}':float(np.percentile(x,k)) for k in (50,95,99)})

def dynamics(paths,data,dt,names):
    x=np.concatenate([np.repeat(np.stack([start(d) for d in data])[None,:,None],len(paths),axis=0),paths],axis=2)
    measures={}
    for name,v in [('xyz_mm',x[...,:3]*1000),('finger_deg',np.degrees(x[...,9:]))]:
        for i,kind in enumerate(['step','velocity','acceleration','jerk']):
            a=np.diff(v,n=max(i,1),axis=2)/(dt/16)**i
            r=np.linalg.norm(a,axis=-1) if name=='xyz_mm' else np.abs(a)
            m=stats(r)
            if name=='finger_deg':
                m['worst_joint']=names[int(np.abs(a).max((0,1,2)).argmax())]
            measures[name+'_'+kind]=m
    rot=rotation(x)
    diff=rot[:,:,1:]@rot[:,:,:-1].swapaxes(-1,-2)
    measures['angle_step_deg']=stats(np.degrees(Rotation.from_matrix(diff.reshape(-1,3,3)).magnitude()))
    return measures

def solve(arm,d,pred):
    # Offline IK for mesh inspection only. The display distinguishes IK from raw targets.
    base=d['base']
    pos=(pred[:,:3]+base[:3])@d['axes'].T+d['origin']
    ori=d['axes']@rotation(pred)@rotation(base)
    sol=[d['q'][0].copy()]
    for xyz,r,p,measured in zip(pos,ori,pred,d['q'][1:]):
        prev=sol[-1][:7]
        def f(q):
            tf=arm.fk(q[None])[-1][0]
            return np.r_[tf[:3,3]-xyz,.08*Rotation.from_matrix(tf[:3,:3]@r.T).as_rotvec(),.0002*(q-prev)]
        row=measured.copy()
        row[:7]=least_squares(f,prev,gtol=1e-10,ftol=1e-10,max_nfev=60).x
        row[7:19]=p[9:]
        sol.append(row)
    q=np.stack(sol)
    layers=arm.fk(q)
    mm=np.linalg.norm(layers[-1][1:,:3,3]-pos,axis=1)*1000
    deg=np.rad2deg(Rotation.from_matrix(layers[-1][1:,:3,:3]@ori.transpose(0,2,1)).magnitude())
    n=d['axes'][:,2]
    clearance=arm.clearance(layers,n,-float(d['floor'])-d['origin']@n)
    return q,dict(min_mm=clearance.min(0).tolist(),max_ik_mm=float(mm.max()),max_ik_deg=float(deg.max()))

def evaluate():
    model=json.loads((RUN/'dataset/manifest.json').read_bytes())
    arm=Arm()
    duration=model['duration_s']
    rows=model['episodes']
    train=np.stack([np.load(RUN/f"dataset/{r['episode']}.npz")['action'] for r in rows if r['split']=='train'])
    ref_file=ROOT/'library/references/tyasencatch-b13e7c94/trajectory.npz'
    ref=np.load(ref_file)['commands'][330:461,7:19]
    fixed=np.zeros((16,21))
    fixed[:,3]=fixed[:,7]=1
    fixed[:,9:]=np.stack([np.interp(GRID[1:]*130,np.arange(131),col) for col in ref.T],1)
    out=dict(report='Mean per episode over 16 equal phases, anchor is ground-truth last-open D435 pose. No approach error.',
             unit=['EE distance mm','SO(3) geodesic deg','12 finger MAE deg'],gate='not_assessed',
             reference='fixed command pose and unblended source recording 330..460, phase-normalized',
             duration_s=duration,meshes=MESHES,mesh_method='offline unconstrained local least squares IK, not hardware',
             manifest_sha256=digest(RUN/'dataset/manifest.json'),ref_sha256=digest(ref_file),
             overlap='not applicable, one shot per closure',seeds=[43,44,45,46,47])
    for split in ['validation','test']:
        subset=[r for r in rows if r['split']==split]
        ids=[r['episode'] for r in subset]
        data=[dict(np.load(RUN/f'dataset/{i}.npz')) for i in ids]
        y=np.stack([d['action'] for d in data])
        p={name:np.broadcast_to(arr,y.shape).copy() for name,arr in [('fixed',fixed),('median',np.median(train,0)),('mean',train.mean(0))]}
        result=dict(ids=ids,metrics={},time_matched={},ik={},dynamics={})
        out[split]=result
        for name in ['dp3','regression']:
            ck=np.load(RUN/f'{name}-{split}.npz')
            assert ck['checkpoint_sha256']==digest(RUN/(name+'.pt'))
            assert np.array_equal(ck['target'],y) and list(ck['ids'])==ids
            preds=ck['pred']
            p[name]=preds[0]
            result['dynamics'][name]=dynamics(preds,data,duration,model['joint_order'][7:19])
            if name=='dp3':
                result['seeds_metrics']=[metric(y,pred) for pred in preds]
                result['first_step_std_mm']=stats(np.linalg.norm(preds[:,:,0,:3].std(0),axis=-1)*1000)
                result['draw_pair_rms_mm']=stats([np.linalg.norm((a[:,:,:3]-b[:,:,:3])*1000,axis=-1)
                    for i,a in enumerate(preds) for b in preds[:i]])
        poses={}
        for name,v in p.items():
            result['metrics'][name]=metric(y,v)
            dt=2.6 if name=='fixed' else duration
            result['time_matched'][name]=metric(y,timed(data,v,dt))
            print(split,name,'mean / end / time',*[np.round(a,2) for a in (result['metrics'][name]['mean'],result['metrics'][name]['end'],result['time_matched'][name]['mean'])],flush=True)
            if name in ('dp3','regression','median'):
                sol,check=zip(*(solve(arm,d,pred) for d,pred in zip(data,v)))
                poses[name+'_q']=np.stack(sol)
                result['ik'][name]=check
        np.savez(RUN/f'{split}-paths.npz',ids=ids,measured=y,**p,**poses)
    (RUN/'evaluation.json').write_text(json.dumps(out,indent=2))
    return out

if __name__=='__main__':
    import sys
    if '--relative' in sys.argv: RUN=RUN/'relative'
    evaluate()
