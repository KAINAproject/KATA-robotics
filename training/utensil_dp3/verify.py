"""Exercise the deployed inference entry point offline with a recorded cloud pair."""
import json
from pathlib import Path
import numpy as np
from kata.trajectory.chasen_model import infer

root = Path('/source')
task = json.loads((root/'library/tasks/sadocompletev2.7.json').read_bytes())
for name in ('chakin','caddy','chasen','kettle'):
    rule = task[name+'_dp3']
    if name in ('chakin','caddy'):
        run = root/f'runs/{name}-dp3'
        summary = json.loads((run/'open_loop/summary.json').read_text())
        ids = summary[f"test-{rule['epoch']}"]['ids']
        for ep in ids:
            with np.load(run/f'dataset/{ep}.npz') as data:
                pair = data['point_cloud'][data['pairs'][0]]
                assert data['counts'][0,1] < 16 <= data['counts'][1,1]
                result = infer(rule,pair,root/'assets/sadocomplete')
                assert np.shape(result['action']) == (16,21)
                np.savez(f'entry-{name}-{ep}.npz', action=result['action'], q=data['q'][1],
                         center=data['origin'], axes=data['axes'])
        print(name,rule['epoch'],ids)
    else:
        result = infer(rule,np.zeros((2,1024,3),np.float32),root/'assets/sadocomplete')
        assert np.shape(result['action']) == (16,21)
        print(name,rule['epoch'])
