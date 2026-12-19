"""Verify production inference against held-out pregrasp recordings."""
from pathlib import Path
import json
import numpy as np
from kata.trajectory.chasen_model import infer

root = Path(__file__).resolve().parents[2]
config = json.loads((root / 'library/tasks/sadocompletev3.1.json').read_bytes())
for name in ('chakin', 'caddy'):
    rule = config[name + '_dp3']
    dataset = root / 'runs' / (name + '-pregrasp') / 'dataset'
    meta = json.loads((dataset / 'manifest.json').read_bytes())
    errors = []
    for row in meta['episodes']:
        if row['split'] != 'test':
            continue
        with np.load(dataset / f"{row['episode']}.npz") as data:
            for pair in data['pairs']:
                out = infer(rule, data['point_cloud'][pair], root / 'assets/sadocomplete', origin=data['origin'])
                assert 'action' not in out and out['sha256'] == rule['sha256']
                xyz = np.asarray(out['endpoint_xyz_m'])
                assert xyz.shape == (3,) and np.isfinite(xyz).all()
                errors.append(np.linalg.norm(xyz - data['action'][-1, :3]) * 1000)
    print(name, len(errors), 'mean, p95, max mm', np.mean(errors), *np.percentile(errors, [95, 100]))
