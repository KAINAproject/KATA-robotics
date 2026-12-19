"""Replay the first and last input pairs of held-out episodes through live inference."""
import json
from pathlib import Path
import numpy as np
from kata.trajectory.chasen_model import infer
from train_xy import SOURCE,FOLDERS,table_xy

root=SOURCE/'assets/sadocomplete'
task=json.loads((SOURCE/'library/tasks/sadocompletev2.8-xy.json').read_bytes())
original=json.loads((SOURCE/'library/tasks/sadocompletev2.8.json').read_bytes())
out=Path('verify')
out.mkdir(exist_ok=True)
for name,folder in FOLDERS.items():
    key=name+'_dp3'
    rule=task[key]
    variant=rule.get('table_xy','original')
    with np.load(Path(name)/variant/'test.npz') as f:
        ids,pred=f['episode'],f['pred']
    errors=[]
    for ep in np.unique(ids):
        with np.load(SOURCE/'runs'/folder/'dataset'/f'{ep}.npz') as d:
            ix=np.flatnonzero(ids==ep)
            assert len(ix)==len(d['pairs'])
            for i in (0,-1):
                pair=d['point_cloud'][d['pairs'][i]]
                origin=d['origin'] if variant!='original' else None
                result=infer(rule,pair,root,origin=origin)
                if origin is not None:
                    np.testing.assert_array_equal(result['table_xy_m'],table_xy(origin))
                action=np.asarray(result['action'])
                assert result['sha256']==rule['sha256']
                delta=abs(action-pred[ix[i]])
                errors.append(delta[:,:3].max()*1000)
                assert errors[-1]<.2 and delta[:,3:].max()<.005
                if i==0:
                    np.savez(out/f'{name}-{ep}.npz',action=action,q=d['q'][1],center=d['origin'],axes=d['axes'])
    if variant!='original':
        assert infer(rule,pair,root,origin=origin)==result
        for invalid in [None,[1,2],[np.nan,0,1]]:
            try: infer(rule,pair,root,origin=invalid)
            except ValueError: continue
            raise AssertionError('Invalid origin accepted')
        assert 'table_xy_m' not in infer(original[key],pair,root)
    print(name,variant,rule['epoch'],len(errors),'pairs, max XYZ component diff mm',max(errors))
