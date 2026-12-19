"""Prepare last-open XYZ labels for the existing endpoint.py vs trainer."""
from pathlib import Path
import json
import sys
import numpy as np


def prepare(name):
    root = Path(__file__).resolve().parents[2] / 'runs'
    src = root / f'{name}-dp3/dataset'
    out = root / f'{name}-pregrasp/dataset'
    meta = json.loads((src / 'manifest.json').read_bytes())
    assert name in ('chakin', 'caddy') and meta['target'] == name
    out.mkdir(exist_ok=True, parents=True)
    meta['label'] = ('last frame before sustained pinch (q17 > 0.85 and q13 + q14 > 0.65 rad)' if name == 'chakin'
                     else 'last frame before sustained thumb or index flexion > baseline + 0.08 rad')
    for row in meta['episodes']:
        filename = f"{row['episode']}.npz"
        with np.load(src / filename) as archive:
            data = dict(archive)
        q = data['q'][:, [13, 14, 16]]
        # Cloth demonstrations already flex the index while approaching.
        closing = ((data['q'][:, 17:18] > .85) & (q[:, :2].sum(1, keepdims=True) > .65)) if name == 'chakin' else q - np.median(q[1:6], axis=0) > .08
        i = int(np.flatnonzero((closing[1:-1] & closing[2:]).any(axis=1))[0])
        assert i > 1 and not closing[i].any(), filename
        row.update(original_grip_ns=row['end_ns'], end_ns=int(data['timestamp_ns'][i]),
                   samples=i-1, pregrasp_index=i)
        trimmed = {k: v if k in ('origin', 'axes') else v[:i-1] if k == 'pairs' else v[:i+1]
                   for k, v in data.items()}
        assert trimmed['pairs'][-1, 1] == i-1
        np.savez(out / filename, **trimmed)
    (out / 'manifest.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    prepare(sys.argv[1])
