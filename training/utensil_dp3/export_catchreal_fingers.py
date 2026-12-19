"""Export the visually verified training lifts used for ceremony actions 03, 09 and 13.

Run with the KATA reference-ik Python environment after validating each session.
Times are MCAP reception times from finger closure onset to just before lift.
"""
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from rosbags.rosbag2 import Reader
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES


ROOT = Path(__file__).resolve().parents[2]
TOPIC = '/kaina/kainacommand/command'
# Session, training split directory, episode, first command index, start/end in ns.
LIFTS = [
    ('yakanCatchReal', 'yakan', 33, 26, 1797419731295581831, 1797419733584502172),
    ('ChakinCatchReal', 'chakin', 34, 7, 1797427339627711928, 1797427341505627930),
    ('NatsumeCatchReal', 'caddy', 25, 7, 1797428002693317361, 1797428004569539271),
]


def export(session, folder, episode, first, start, end):
    manifest = (ROOT / f'runs/{folder}-dp3/dataset/manifest.json').read_bytes()
    meta = json.loads(manifest)
    row = next(r for r in meta['episodes'] if r['episode'] == episode and r['split'] == 'train')
    root = ROOT.parent / 'kaina-policy-platform/data/recordings' / session
    raw = json.loads((root / 'manifest.json').read_bytes())
    if raw['session_id'] != meta['session'] or raw['drops'] or raw['drop_ranges']:
        raise ValueError(f'Invalid source session: {session}')
    source = root / row['source']
    with next(source.glob('*.mcap')).open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != row['sha256']:
            raise ValueError(f'MCAP digest differs for {source}')
    codec = Ros2CdrCodec()
    times, commands = [], []
    joints = slice(first, first + 12)
    with Reader(source) as bag:
        channels = [c for c in bag.connections if c.topic == TOPIC]
        for _, t, data in bag.messages(channels, start=start, stop=end + 1):
            command = codec.deserialize_command(data)
            if command['names'] != list(KAINA_COMMAND_NAMES) or not np.all(np.asarray(command['modes'][joints]) == 1):
                raise ValueError('Expected absolute KAINA joint position commands')
            times.append(t)
            commands.append(command['targets'][joints])
    stamps = start + np.rint(np.linspace(0., 1., 17)[1:] * (end - start)).astype('int64')
    indices = np.searchsorted(times, stamps, side='right') - 1
    if min(indices) < 0 or np.any(np.diff(times) < 0) or max(stamps - np.asarray(times)[indices]) >= 50_000_000:
        raise ValueError('Missing or stale command during closure')
    asset = dict(session=session, session_id=meta['session'], episode=episode,
                 mcap_sha256=row['sha256'], manifest_sha256=sha256(manifest).hexdigest(),
                 start_ns=start, end_ns=end, topic=TOPIC, joint_names=KAINA_COMMAND_NAMES[joints],
                 units='rad', commands=np.asarray(commands)[indices].tolist())
    path = ROOT / 'library/references' / f'{session}-{episode}-fingers.json'
    path.write_text(json.dumps(asset, indent=2, allow_nan=False) + '\n')
    print(path.name, sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    for lift in LIFTS:
        export(*lift)
