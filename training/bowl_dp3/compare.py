"""Pair predictions from each single-hand run with the original shared run."""
import csv
import json
from pathlib import Path

import numpy as np

runs = Path(__file__).resolve().parents[2] / 'runs'
common = runs / 'bowl-dp3/open_loop'
shared = json.loads((common/'summary.json').read_text())
for hand in ('left', 'right'):
    run = runs / f'bowl-dp3-{hand}'
    out = run / 'open_loop'
    result = json.loads((out/'summary.json').read_text())
    meta = json.loads((run/'dataset/manifest.json').read_text())
    assert result['seed'] == shared['seed']
    assert meta['parent_sha256'] == shared['contract']['manifest']
    assert meta['hand'] == hand
    rows = []
    for r in meta['episodes']:
        split, ep = r['split'], r['episode']
        assert ep in shared['contract']['split'][split]
        assert ep in result['contract']['split'][split]
        if split == 'train':
            continue
        with np.load(common/f'{ep}.npz') as old, np.load(out/f'{ep}.npz') as new:
            for k in ('gt','valid'):
                np.testing.assert_array_equal(old[k],new[k])
            errors = [float(a['mm'][-4,3]) for a in (old,new)]
            rows.append(dict(split=split,hand=hand,group=r['group'],session=r['session'],
                             recording=r['recording'],episode=ep,shared_mm=errors[0],
                             dedicated_mm=errors[1],change_mm=errors[1]-errors[0]))
    with (out/'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(hand, 'epoch',result['epoch'])
    for k, v in result['splits']['test'].items():
        if not k.startswith(('side/','group/')):
            continue
        old = shared['splits']['test'][k]
        assert old['targets']==v['targets']
        print(k, v['episodes'], 'shared / dedicated', *[round(x['four_to_end_mm'],2) for x in (old,v)],
              'within10',v['four_within10'],'mean / rmse',round(v['mean_mm'],2),round(v['rmse_mm'],2))
