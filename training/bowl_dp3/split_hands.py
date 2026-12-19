"""Create separate datasets from the verified bilateral run, preserving episode IDs."""
import hashlib
import json
import shutil
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parents[2] / 'runs'
parent = root / 'bowl-dp3'
manifest = parent / 'dataset/manifest.json'
contract = json.loads((parent / 'contract.json').read_bytes())
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == contract['manifest']
for side, name in enumerate(('right', 'left')):
    meta = json.loads(manifest.read_bytes())
    rows = [r for r in meta['episodes'] if r['side'] == side]
    meta.update(episodes=rows, hand=name, parent_sha256=contract['manifest'])
    meta['excluded'] = [r for r in meta['excluded'] if r['group'].startswith('left') == bool(side)]
    if side:
        meta['action'][9:] = meta['left_fingers']
    dest = root / f'bowl-dp3-{name}' / 'dataset'
    dest.mkdir(parents=True)
    for r in rows:
        i = r['episode']
        assert i in contract['split'][r['split']]
        src = parent / 'dataset' / f'{i}.npz'
        assert hashlib.sha256(src.read_bytes()).hexdigest() == r['sha256']
        shutil.copyfile(src, dest / src.name)
    (dest / 'manifest.json').write_text(json.dumps(meta, indent=2))
    print(name, Counter(r['split'] for r in rows))
