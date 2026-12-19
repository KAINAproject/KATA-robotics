"""Audit label conventions, fitting and dependence on observed wrist images."""
from collections import defaultdict
import json
import numpy as np
from scipy.spatial.transform import Rotation

from dual import CONFIG, ComparisonHead
from refit import REV, D, batch, digest, groups, labels, read, transforms, _MANIFEST


def vector(m):
    return np.r_[m[:3, 3] * 1000, np.rad2deg(Rotation.from_matrix(m[:3, :3]).as_rotvec())].tolist()


def audit():
    rng = np.random.default_rng(156)
    groups_by_ref = groups(read(_MANIFEST))
    data = defaultdict(lambda: defaultdict(list))
    examples = {}
    report = dict(dataset_sha256=digest(_MANIFEST), dual_sha256=digest(CONFIG),
                  control='seed 156, shuffle the RGB pair and patch descriptors together within each clip, keep measured palm at the true time',
                  translation='mm in the current palm frame', rotation='rotation vector in degrees',
                  samples=examples)
    for ref, clips in groups_by_ref.items():
        head = ComparisonHead(ref)
        with np.load(D / (ref + '.npz')) as raw:
            reference = raw['palm'][-1]
        for split in ('train', 'dev', 'test'):
            part = [c for c in clips if c['split'] == split]
            if not part:
                continue
            obs, current = batch(part)
            relative = transforms(labels(part, current))
            gt = current @ relative
            predictions = head.predict(obs, current)
            hold = np.linalg.norm(relative[:, :3, 3], axis=1) * 1000
            data[split]['hold'].append(np.c_[hold, hold])
            if split == 'test':
                order, start = [], 0
                for c in part:
                    stop = start + c['count']
                    order.extend(rng.permutation(np.arange(start, stop)))
                    start = stop
                control = head.predict([x[np.asarray(order)] for x in obs[:3]], current)
                predictions.update({k + '_shuffled': v for k, v in control.items()})
            for mode, arr in predictions.items():
                mm = np.linalg.norm(arr[:, :3, 3] - relative[:, :3, 3], axis=1) * 1000
                data[split][mode].append(np.c_[mm, hold])
            start = 0
            for c in part:
                last = start + c['count'] - 1
                with np.load(D / (c['key'] + '.npz')) as raw:
                    np.testing.assert_allclose(gt[start:last+1], np.broadcast_to(raw['goal'], gt[start:last+1].shape), atol=1e-9)
                    stamp = raw['stamp']
                if split == 'test':
                    frames = {}
                    for i in (start, last):
                        frames[str(i-start)] = dict(wrist_ns=str(stamp[i-start]), remaining_mm=hold[i],
                            target=vector(relative[i]), **{k:vector(v[i]) for k,v in predictions.items() if not k.endswith('shuffled')})
                    examples[c['key']] = dict(ref=ref, training_clips=sum(z['split']=='train' for z in clips),
                         last_image_before_goal_ms=(c['grasp_ns']-int(stamp[-1]))/1e6, frames=frames,
                         reference_vs_actual_goal_mm=np.linalg.norm(reference[:3, 3]-gt[last, :3, 3])*1000,
                         reference_vs_actual_goal_deg=np.rad2deg(Rotation.from_matrix(reference[:3,:3].T@gt[last,:3,:3]).magnitude()))
                start = last + 1
    stats = {}
    for split, modes in data.items():
        stats[split] = {}
        for mode, parts in modes.items():
            err, hold = np.vstack(parts).T
            near = hold <= 30
            stats[split][mode] = dict(n=len(err), mean_mm=err.mean(), p95_mm=np.quantile(err,.95),
                                      near_count=int(near.sum()), near_mm=err[near].mean())
            print(split, mode, np.round([err.mean(), np.quantile(err,.95),err[near].mean()],3))
    report['scores'] = stats
    (REV / 'input-output.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    audit()
