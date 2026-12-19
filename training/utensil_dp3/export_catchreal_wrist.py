"""Sample measured wrist poses at the same stamps as CatchReal finger commands."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

root = Path(__file__).resolve().parents[2]
for name, session, episode in [('chakin', 'ChakinCatchReal', 34), ('caddy', 'NatsumeCatchReal', 25)]:
    folder = root / 'runs' / f'{name}-dp3'
    base = root / 'library/references' / f'{session}-{episode}'
    fingers = json.loads(Path(f'{base}-fingers.json').read_bytes())
    manifest = (folder / 'dataset/manifest.json').read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == fingers['manifest_sha256']
    row = next(r for r in json.loads(manifest)['episodes'] if r['episode'] == episode)
    assert row['sha256'] == fingers['mcap_sha256']
    data = np.load(folder / f'cache/{episode}.npz')
    t = (data['t'] - row['end_ns']) / 1e9
    poses = data['pose']
    assert np.min(abs(t)) == 0 and np.all(np.diff(t) > 0)
    n = data['normal'] / np.linalg.norm(data['normal'])
    y = np.cross(n, [1., 0., 0.])
    y /= np.linalg.norm(y)
    axes = np.column_stack((np.cross(y, n), y, n))
    ticks = np.linspace(fingers['start_ns'] - row['end_ns'], fingers['end_ns'] - row['end_ns'], 17) / 1e9
    xyz = (poses[:, :3, 3] - poses[np.argmin(abs(t)), :3, 3]) @ axes
    delta = np.column_stack([np.interp(ticks, t, col) for col in xyz.T])
    rotation = Slerp(t, Rotation.from_matrix(axes.T @ poses[:, :3, :3]))(ticks)
    path = Path(f'{base}-wrist.json')
    path.write_text(json.dumps(dict(session=session, episode=episode, offset_m=delta.tolist(),
                                    rotation=rotation.as_matrix().tolist(), duration_s=float(np.ptp(ticks)))) + '\n')
    print(name, hashlib.sha256(path.read_bytes()).hexdigest(), delta[0])

    # Trim the stationary lead-in. Include the interpolated first pinch pose.
    entry = (row['start_ns'] - row['end_ns']) / 1e9
    start = ticks[0] - (2.2 if name == 'chakin' else 6.8)
    samples = np.r_[t[(t >= start) & (t < ticks[0] - .02)], ticks[0]]
    assert samples[0] < entry < samples[-1]
    def sample(values):
        return np.column_stack([np.interp(samples, t, col) for col in values.T]).tolist()
    path = Path(f'{base}-approach.json')
    reach = dict(session=session, episode=episode, times=(samples-samples[0]).tolist(),
                 entry_s=entry-samples[0], xyz=sample((poses[:, :3, 3]-data['center']) @ axes),
                 rotation=Slerp(t, Rotation.from_matrix(axes.T @ poses[:, :3, :3]))(samples).as_matrix().tolist(),
                 fingers=sample(data['q'][:, 7:19]))
    path.write_text(json.dumps(reach, allow_nan=False) + '\n')
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
