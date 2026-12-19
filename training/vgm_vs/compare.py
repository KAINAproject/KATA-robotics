"""Paired open loop on the original recorded wrist observations with no feedback."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from evaluate import summarize, poses, names
from prepare import read, checked, digest, D
from dual import CONFIG, ComparisonHead
from refit import REV, TRAIN, groups, batch, VARIANTS

E=REV/'open_loop'
OLD=Path('open_loop')


def evaluate():
    E.mkdir(exist_ok=True,parents=True)
    selection=read(TRAIN/'selection.json')
    checked(Path(__file__).with_name('refit.py'),selection['train_sha256'])
    src=read(OLD/'summary.json')
    checked(OLD/'position_predictions.csv',src['predictions_sha256'])
    manifest=read(checked(D/'manifest.json',src['dataset_sha256']))
    prior=read(TRAIN/'prior.json')
    assert prior['selection_sha256']==digest(TRAIN/'selection.json')
    results={mode:defaultdict(list) for mode in ['before',*VARIANTS,'adapted','dual']}
    summary=dict(dual_sha256=digest(CONFIG),prior_sha256=digest(TRAIN/'prior.json'),selection_sha256=digest(TRAIN/'selection.json'),original_sha256=digest(OLD/'summary.json'),
                 dataset_sha256=src['dataset_sha256'],root=manifest['root'],clips={},scores={},
                 protocol='same timestamp and current palm; remaining <= 30 mm defines near; no IK or feedback')
    rows=[]
    for ref,clips in groups(manifest).items():
        head=ComparisonHead(ref)
        for c in clips:
            if c['split']!='test':continue
            key=c['key']
            group=src['clips'][key]['group']
            checked(D/(key+'.npz'),c['sha256'])
            obs,curr=batch([c])
            predictions=head.predict(obs,curr)
            with np.load(OLD/(key+'.npz')) as base, np.load(D/(key+'.npz')) as raw:
                np.testing.assert_array_equal(curr,base['current'])
                np.testing.assert_array_equal(raw['stamp'],base['stamp'])
                gt=np.broadcast_to(raw['goal'],curr.shape)
                np.testing.assert_array_equal(gt,base['gt'])
                pred={'before':base['pred'],**{m:curr@p for m,p in predictions.items()}}
                remain=np.linalg.norm(curr[:,:3,3]-gt[:,:3,3],axis=1)*1000
                data=dict(stamp=raw['stamp'],current=curr,gt=gt)
                stats={}
                for mode,m in pred.items():
                    np.testing.assert_allclose(np.linalg.det(m[:,:3,:3]),1.,atol=1e-5)
                    vec=1000*(m[:,:3,3]-gt[:,:3,3])
                    mm=np.linalg.norm(vec,axis=1)
                    deg=Rotation.from_matrix(m[:,:3,:3]@gt[:,:3,:3].transpose(0,2,1)).magnitude()*180/np.pi
                    travel=1000*np.linalg.norm(m[:,:3,3]-curr[:,:3,3],axis=1)
                    data.update({mode:m,mode+'_mm':mm,mode+'_deg':deg})
                    block=np.column_stack([vec,deg,remain,travel])
                    for k in ('total',group,'ceremony' if c['id']==1100 else 'individual',c['side']):
                        results[mode][k].append(block)
                    stats[mode]=dict(**summarize(block),last_mm=mm[-1],worst=int(mm.argmax()))
                    for i,v in enumerate(poses(m)):
                        rows.append([key,group,mode,i,raw['stamp'][i],ref,remain[i],*v,*vec[i],mm[i],deg[i],travel[i]])
                np.testing.assert_allclose(base['mm'],data['before_mm'],atol=1e-7)
                np.savez(E/(key+'.npz'),**data)
                summary['clips'][key]=dict(group=group,ref=ref,count=len(curr),scores=stats)
                print(key,'mean / final',[(round(s['all']['position_mm']['mean'],1),round(s['last_mm'],1)) for s in stats.values()])
    assert set(src['clips'])==set(summary['clips'])
    for mode,byset in results.items():
        summary['scores'][mode]={}
        for key,parts in byset.items():
            samples=np.vstack(parts)
            err=np.linalg.norm(samples[:,:3],axis=1)
            near=samples[:,4]<=30
            summary['scores'][mode][key]=dict(**summarize(samples),
                improved_over_hold_near=int((err[near]<samples[near,4]).sum()),
                median_command_mm=float(np.median(samples[:,5])),
                far_corrected_mean_mm=float(err[~near].mean()),
                far_before_mean_mm=float(samples[~near,4].mean()))
    with (E/'position_predictions.csv').open('w') as fp:
        w=csv.writer(fp)
        w.writerow(['key','group','model','frame','wrist_ns','ref','remaining_mm',*names,
                    'dx_mm','dy_mm','dz_mm','mm','deg','predicted_motion_mm'])
        w.writerows(rows)
    summary['predictions_sha256']=digest(E/'position_predictions.csv')
    (E/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
