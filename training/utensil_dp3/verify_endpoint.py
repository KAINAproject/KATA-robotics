"""Compare live endpoint inference with the held-out pregrasp evaluation."""
import csv
import json
from pathlib import Path
import numpy as np
from kata.trajectory.chasen_model import infer

src = Path('/source')
rule = json.loads((src/'library/tasks/sadocompletev2.8-xy.json').read_text())['chasen_dp3']
errors = []
for row in csv.DictReader(open('comparison.csv')):
    if row['kind'] != 'vs' or row['split'] != 'test' or row['stage'] != 'four':
        continue
    d = np.load(f"dataset/{row['episode']}.npz")
    pair = d['point_cloud'][d['pairs'][-4]]
    r = infer(rule, pair, src/'assets/sadocomplete', origin=d['origin'])
    assert 'action' not in r and r['sha256'] == rule['sha256']
    delta = (np.array(r['endpoint_xyz_m']) - d['action'][-1,:3])*1000
    np.testing.assert_allclose(delta, [float(row[k]) for k in ('x','y','z')], atol=.15)
    errors.append(np.linalg.norm(delta))
assert len(errors) == 5
print('Mean endpoint error (mm)', np.mean(errors))
