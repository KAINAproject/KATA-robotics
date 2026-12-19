"""Check the packaged late approach against the held-out pregrasp evaluation."""
import csv,json
from pathlib import Path
import numpy as np
from kata.trajectory.chasen_model import infer
src=Path('/source')
rule=json.loads((src/'library/tasks/sadocompletev2.8-xy.json').read_text())['chasen_dp3']
out=Path('check')
out.mkdir(exist_ok=True)
for row in csv.DictReader(open('comparison.csv')):
    if row['kind']!='weighted' or row['split']!='test' or row['stage']!='four':continue
    ep=row['episode']
    d=np.load(f'dataset/{ep}.npz')
    z=np.load(src/f'runs/chasen-dp3-entry/cache/{ep}.npz')
    pair=d['point_cloud'][d['pairs'][-4]]
    def run(late):
        r=infer(rule,pair,src/'assets/sadocomplete',origin=d['origin'],pregrasp=late)
        assert r['sha256']==(rule['pregrasp'] if late else rule)['sha256']
        return np.array(r['action'])
    pred=run(True)
    np.testing.assert_array_equal(pred,run(True))
    assert not np.allclose(pred,run(False))
    delta=(pred[3,:3]-d['action'][-1,:3])*1000
    np.testing.assert_allclose(delta,[float(row[k]) for k in ('x','y','z')],rtol=0,atol=.15)
    print(ep,delta.round(2))
    np.savez(out/f'{ep}.npz',action=pred,center=d['origin'],axes=d['axes'],q=d['q'][-5],offset=z['offset'])
