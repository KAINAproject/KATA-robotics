"""Replay all observations with an identity predictor to verify the gate."""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kata.chasen_dp3 import ChasenDP3

g = np.load('geometry.npz')
rays = g['rays'] * np.float32(g['scale'])
cam = g['mount'][:3, 3].astype('f')
unit = rays / np.linalg.norm(rays, axis=2, keepdims=True)
rows = json.loads(Path('dataset/manifest.json').read_text())['episodes']
for row in rows:
    ep = row['episode']
    a = np.load(f'cache/{ep}.npz')
    d = dict(np.load(f'dataset/{ep}.npz'))
    c, R = d['origin'], d['axes']
    floor = -float(c @ R[:, 2] + a['offset'])
    gate = ChasenDP3(d['point_cloud'][0], c, R, floor, lambda x: x, np.random.default_rng(ep))
    roi = np.linalg.norm(np.cross(unit, c-cam), axis=2) < .101
    ray = rays[roi]
    z, poses = a['z'], a['pose']
    indices = d['source_index']
    j = 0
    for i in range(indices[0], indices[-1]+1):
        depth = z[i][roi]
        points = ray * depth[:, None] + cam
        pair = gate.step(points[depth > 0], poses[i])
        if i < indices[1]:
            assert pair is None
        else:
            j += 1
            assert indices[j] == i
            np.testing.assert_array_equal(pair, d['point_cloud'][[0, j]])
            assert (~d['whisk_region'][j]).any()
    assert j == row['samples'] + 1
print('Matched', len(rows), 'episodes,', sum(r['samples'] for r in rows), 'samples')
