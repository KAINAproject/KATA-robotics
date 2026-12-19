"""Export one verified chasenCatchReal grasp, keeping its absolute command targets."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'runs/chasen-closure-command/dataset'


def export():
    manifest = (DATA / 'manifest.json').read_bytes()
    meta = json.loads(manifest)
    if meta['version'] != 'chasen-command-closure-v1' or meta['phase'] != np.linspace(0, 1, 17)[1:].tolist():
        raise ValueError('Expected 16 uniformly spaced future commands')
    with (ROOT / 'runs/chasen-openloop-errors/train-cm/angles.csv').open() as f:
        lifts = {(int(r['episode']), int(r['grip_ns'])) for r in csv.DictReader(f)
                 if r['visually_verified_lift'] == 'True'}
    episodes = [e for e in meta['episodes'] if e['split'] == 'train'
                and (e['episode'], e['end_ns']) in lifts]
    trajectories = []
    for e in episodes:
        path = DATA / f"{e['episode']}.npz"
        if sha256(path.read_bytes()).hexdigest() != e['sha256']:
            raise ValueError(f'Unexpected dataset file {path}')
        with np.load(path) as data:
            q = data['command'][:, 7:19]
            np.testing.assert_array_equal(q[1:].astype('f'), data['action'][:, 9:])
            trajectories.append(q)
    # Choose a single demonstration. The median is used only for ranking.
    q = np.stack(trajectories)
    error = np.abs(q - np.median(q, axis=0)).mean(axis=(1, 2))
    index = int(error.argmin())
    e = episodes[index]
    asset = dict(session='chasenCatchReal', session_id=meta['session'], episode=e['episode'],
                 mcap_sha256=e['mcap_sha256'], manifest_sha256=sha256(manifest).hexdigest(),
                 start_ns=e['start_ns'], end_ns=e['end_ns'], topic=meta['target_topic'],
                 joint_names=meta['command_names'][7:19], units='rad', commands=q[index, 1:].tolist())
    path = ROOT / 'library/references' / f"chasenCatchReal-{e['episode']}-fingers.json"
    path.write_text(json.dumps(asset, indent=2, allow_nan=False) + '\n')
    print(len(episodes), 'verified lifts, mean deviation (deg)', np.rad2deg(error[index]))
    print(path, sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    export()
