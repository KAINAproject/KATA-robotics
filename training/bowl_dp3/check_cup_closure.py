"""Compare v3.1 runtime outputs against validation draws in a networkless wrist container."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from kata.trajectory.chasen_model import infer

src = Path('/source')
task = json.loads((src/'library/tasks/sadocompletev3.1.json').read_bytes())
for hand in ('right', 'left'):
    rule = task[hand+'_cup_dp3']
    root = src/'runs'/('CupCatchRealRight-dp3-ee-xyz' if hand == 'right' else 'CupCatchRealLeft-dp3-balanced-ee-xyz')
    val = np.load(root/'validation.npz')
    times, predictions = [], []
    for ep in np.unique(val['episode']):
        d = dict(np.load(root/f'dataset/{ep}.npz'))
        for pair in d['pairs']:
            i = pair[1]
            state = d['action'][i,:3]
            start = perf_counter()
            response = infer(rule, d['point_cloud'][pair], origin=d['origin'], measured_state=state)
            times.append(1000*(perf_counter()-start))
            assert response['sha256'] == rule['sha256']
            predictions.append(response['action'])
    pred = np.asarray(predictions)
    assert pred.shape == val['pred'].shape == (len(times),9)
    delta = np.linalg.norm(pred[:,:3]-val['pred'][:,:3],axis=1)*1000
    print(hand,len(times),'max xyz delta mm',delta.max(),'warm p50/p95 ms',np.percentile(times[1:],[50,95]))
    assert np.isfinite(pred).all() and delta.max()<1
    assert abs(pred[:,3:]-val['pred'][:,3:]).max()<.02
