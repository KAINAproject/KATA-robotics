"""Offline motion checks. No controller, output to the robot or replay clock."""
import json
import numpy as np
from command_eval import RUN, ANCHOR, split_data, read, summarize
from command_data import ROOT, Arm
from closure_eval import rotation, solve, stats, errors
from closure_geometry import MESHES

def as_delta(p,base):
    r=rotation(p)@rotation(base).T
    return np.c_[p[:,:3]-base[None,:3],r[:,:,0],r[:,:,1],p[:,9:]]

def motion_metrics(q,dt,names):
    out={}
    for group,idx in [('right',slice(0,19)),('arm',slice(0,7)),('fingers',slice(7,19))]:
        metrics={}
        for n,kind in enumerate(('step','speed','acceleration','jerk')):
            delta=abs(np.diff(q[...,idx],n=max(n,1),axis=2))/dt**n
            m=stats(delta)
            k=np.unravel_index(np.argmax(delta),delta.shape)
            m.update(worst_joint=names[idx][k[-1]],sample_count=int(delta.size),seed_count=len(q))
            metrics[kind]=m
        out[group]=metrics
    return out

def check():
    meta=read(RUN/'dataset/manifest.json')
    limits=read(ANCHOR/'finger_range.json')
    rule=read(ROOT/'library/tasks/sadocompletev3.json')['chasen_dp3']
    arm=Arm()
    dt=meta['duration_s']/16
    names=meta['command_names'][:19]
    assert limits['names']==names[7:19]
    report=dict(joint_names=names,units='rad, s',dt=dt,seeds=[43,44,45,46,47],thresholds='no joint thresholds agreed',
        gate='not_assessed',meshes=MESHES,ik='offline local least squares for kinematic inspection only, without joint or rate constraints',
        bounded='same EE as raw, clip fingers to training command extrema, no controller limits or smoothing')
    for split in ['test','validation']:
        ids,base,y,paths=split_data(split)
        ds=[dict(np.load(RUN/f'dataset/{i}.npz')) for i in ids]
        data=dict(ids=ids)
        info=dict(ids=ids.tolist())
        report[split]=info
        for key in ['anchored','old','teacher','median','measured']:
            p=paths[key]
            poses=[];metrics=[]
            for seed in p if key in ('old','anchored') else p[:1]:
                rows=[]
                for d,pred in zip(ds,seed):
                    if key=='teacher':
                        q=d['command']
                        n=d['axes'][:,2]
                        gap=arm.clearance(arm.fk(q),n,-float(d['floor'])-d['origin']@n)
                        m=dict(min_mm=gap.min(0),max_ik_mm=0.,max_ik_deg=0.)
                    else:
                        q,m=solve(arm,dict(q=d['command'],base=d['base_command'],axes=d['axes'],origin=d['origin'],
                                      floor=d['floor']),as_delta(pred,d['base_command']))
                    rows.append(q)
                    metrics.append(m)
                poses.append(rows)
            qs=np.array(poses)
            assert np.isfinite(qs).all()
            data[key]=qs
            x=np.concatenate((np.broadcast_to(base[None,:,None],(*p.shape[:2],1,21)),p),2)
            steps=errors(x[:,:,1:],x[:,:,:-1])
            frac=(p[...,9:]<np.array(limits['lower'])-1e-6)|(p[...,9:]>np.array(limits['upper'])+1e-6)
            info[key]=dict(min_mm=np.min([m['min_mm'] for m in metrics],axis=0).tolist(),
                max_ik_mm=float(max(m['max_ik_mm'] for m in metrics)),max_ik_deg=float(max(m['max_ik_deg'] for m in metrics)),
                above_ee_step_fraction=float((steps[...,0]>rule['max_step_m']*1000).mean()),
                above_rotation_step_fraction=float((steps[...,1]>np.rad2deg(rule['max_rotation_rad'])).mean()),
                outside_train_fraction=frac.mean((0,1,2)).tolist(),
                peak_mpa_pip_deg=np.degrees(p[...,[18,16]]).max((0,1,2)).tolist(),
                motion=motion_metrics(qs,dt,names))
            if key=='anchored':
                safe=p.copy()
                safe[...,9:]=np.clip(p[...,9:],limits['lower'],limits['upper'])
                bounded_q=qs.copy()
                bounded_q[:,:,1:,7:19]=safe[...,9:]
                data['bounded']=bounded_q
                data['bounded_commands']=safe
                info['bounded']=dict(motion=motion_metrics(bounded_q,dt,names),metrics=summarize(safe,y,base,dt,names[7:]),
                    peak_mpa_pip_deg=np.degrees(safe[...,[18,16]]).max((0,1,2)).tolist())
            print(split,key,'gaps',np.round(info[key]['min_mm'],2),'IK err mm',round(info[key]['max_ik_mm'],3),
                  'peak',np.round(info[key]['peak_mpa_pip_deg'],2),flush=True)
        np.savez_compressed(ANCHOR/(split+'-ik.npz'),**data)
    (ANCHOR/'motion.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':check()
