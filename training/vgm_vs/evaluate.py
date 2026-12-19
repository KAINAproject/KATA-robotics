"""Held-out, observation-anchored 6DoF goal evaluation. Never run IK."""
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from train import GROUPS, MODELS, restore, tensors, files_for, BATCH
from features import D, OUT, WEIGHTS, SEED
from prepare import read, digest, checked

E=Path('open_loop')
names=['x','y','z','qx','qy','qz','qw']


def poses(m):
    return np.column_stack([m[:,:3,3],Rotation.from_matrix(m[:,:3,:3]).as_quat()])


def stats(x):
    return dict(mean=float(x.mean()),rmse=float(np.sqrt(np.mean(x*x))),p50=float(np.median(x)),
                p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)),maximum=float(x.max()))


def metrics(x):
    norm=np.linalg.norm(x[:,:3],axis=1)
    return dict(count=len(x),position_mm=stats(norm),angle_deg=stats(x[:,3]),
        abs_xyz_mae_mm=np.abs(x[:,:3]).mean(axis=0).tolist(),xyz_rmse_mm=np.sqrt((x[:,:3]**2).mean(0)).tolist(),
        over10mm=int((norm>10).sum()),over30mm=int((norm>30).sum()),remaining_mm=stats(x[:,4]))


def summarize(samples):
    near=samples[samples[:,4]<=30]
    return dict(all=metrics(samples),within30=metrics(near) if len(near) else None)


@torch.no_grad()
def run():
    E.mkdir(exist_ok=True)
    manifest=read(D/'manifest.json')
    test=[c for c in manifest['clips'] if c['split']=='test']
    index={c['key']:c for c in manifest['clips']}
    config=read(OUT/'config.json')
    checked(WEIGHTS,config['sha256'])
    result=dict(protocol='measured wrist-time EE @ predicted relative goal vs measured closure/approach goal',
                seed=SEED,root=manifest['root'],dataset_sha256=digest(D/'manifest.json'),
                no_commands=True,models={},clips={},source={},gate='not_assessed',encoder=config)
    frames={}
    with (E/'position_predictions.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['group','key','session','source_episode','side','reference','frame','wrist_ns','t_s','goal_ns',
                    *[f'{s}_{n}' for s in ['current','target','prediction','delta'] for n in names],
                    'dx_mm','dy_mm','dz_mm','angle_deg','remaining_mm','error_mm'])
        for group,sources in GROUPS.items():
            report=MODELS/(group+'.json')
            for _ in range(900):
                if report.exists():break
                time.sleep(2)
            clips=files_for(sources)
            record=read(report)
            cfg=record['config']
            assert cfg['encoder']==config
            for name in sources:
                checked(D/(name+'.json'),cfg['data'][name])
            for s in ('train','dev','test'):
                assert cfg['splits'][s]==[c['key'] for c in clips if c['split']==s]
            model,full=restore(group)
            out=[]
            for c in clips:
                if c['split']!='test':continue
                key=c['key']
                assert index[key]==c and index[c['ref']]['split']=='train'
                z,tokens,goal=tensors([index[c['ref']],c],'test')
                x=tokens if full else z
                delta=torch.cat([model(batch) for batch in x.split(BATCH)]).cpu().numpy()
                with np.load(checked(D/(key+'.npz'),c['sha256'])) as a:
                    current,t,q=a['palm'],a['stamp'],a['q']
                    gt=np.broadcast_to(a['goal'],current.shape)
                n=len(t)
                assert n==c['count']==len(delta)
                np.testing.assert_allclose(current@goal.cpu().numpy(),gt,atol=1e-6)
                mat=np.tile(np.eye(4),(n,1,1))
                mat[:,:3]=delta
                pred=current@mat
                np.testing.assert_allclose(np.linalg.det(pred[:,:3,:3]),1.,atol=2e-5)
                rot=np.rad2deg(Rotation.from_matrix(pred[:,:3,:3]@gt[:,:3,:3].transpose(0,2,1)).magnitude())
                xyz=(pred[:,:3,3]-gt[:,:3,3])*1000
                dist=np.linalg.norm(current[:,:3,3]-gt[:,:3,3],axis=1)*1000
                err=np.linalg.norm(xyz,axis=1)
                frames[key]=np.column_stack([xyz,rot,dist])
                out.append(frames[key])
                info=dict(group=group,count=n,worst=int(err.argmax()),last_mm=float(err[-1]),
                          **summarize(frames[key]))
                result['clips'][key]=info
                np.savez(E/(key+'.npz'),current=current,gt=gt,pred=pred,delta=mat,q=q,stamp=t,mm=err,deg=rot)
                for i,v in enumerate(np.column_stack([poses(m) for m in (current,gt,pred,mat)])):
                    w.writerow([group,key,c['session'],c['episode'],c['side'],c['ref'],i,t[i],(t[i]-t[0])/1e9,
                                c['grasp_ns'],*v,*frames[key][i],err[i]])
            f.flush()
            metrics_group=summarize(np.vstack(out))
            result['models'][group]=dict(**metrics_group,selected=record['selected'],sha256=record['sha256'])
            print(group,metrics_group['all']['position_mm'],metrics_group['within30']['position_mm'])
            del model
    assert set(frames)=={c['key'] for c in test}
    for name in manifest['sources']:
        result['source'][name]=summarize(np.vstack([frames[c['key']] for c in test if c['source']==name]))
    for side in ('right','left'):
        result[side]=summarize(np.vstack([frames[c['key']] for c in test if c['side']==side]))
    result['total']=summarize(np.vstack(list(frames.values())))
    result['predictions_sha256']=digest(E/'position_predictions.csv')
    (E/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('all',result['total'])


if __name__=='__main__':
    run()
