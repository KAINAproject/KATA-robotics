"""Export the open-hand approach from chasenCatchReal or yakanCatchReal."""
import hashlib
import json
from pathlib import Path

import numpy as np


def export(root, output, *, kettle=False):
    number = 0 if kettle else 33
    manifest = json.loads((root/'dataset/manifest.json').read_bytes())
    episode, = [e for e in manifest['episodes'] if e['episode'] == number and e['split'] == 'train']
    source = root/f'dataset/{number}.npz'
    with np.load(source) as data, np.load(root/f'cache/{number}.npz') as cache:
        indices = data['source_index']
        np.testing.assert_array_equal(cache['t'][indices], data['timestamp_ns'])
        np.testing.assert_allclose(cache['q'][indices], data['q'], atol=1e-6)
        # Start after thumb preparation, stop before flexion begins.
        if kettle:
            start = 20
            stop = int(indices[1:][np.flatnonzero(data['q'][1:,26:33].mean(axis=1) > .08)[0]])
        else:
            start = 25
            stop = int(indices[np.flatnonzero(data['q'][:,14] > .08)[0]-1])
        assert start < indices[1] < stop
        span = slice(start, stop)
        poses = cache['pose'][span].astype(float)
        axes = data['axes']
        xyz = (poses[:,:3,3]-data['origin']) @ axes
        rotation = axes.T @ poses[:,:3,:3]
        times = (cache['t'][span]-cache['t'][start])*1e-9
        ref = dict(session=manifest['session'], episode=episode, dataset_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   start=start, entry=int(indices[1])-start, times=times.tolist(), xyz=xyz.tolist(),
                   rotation=rotation.tolist())
        if kettle:
            ref['left'] = cache['q'][span,19:].tolist()
        else:
            ref['right'] = cache['q'][span,:19].tolist()
        output.write_text(json.dumps(ref, allow_nan=False)+'\n')
        print(hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == '__main__':
    export(Path('runs/chasen-dp3-entry'), Path('library/references/chasenCatchReal-33.json'))
    export(Path('runs/yakan-dp3'), Path('library/references/yakanCatchReal-0.json'), kettle=True)
