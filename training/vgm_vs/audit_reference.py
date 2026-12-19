"""Diagnostic only. A future image is NEVER a deployable reference or a selection signal."""
import json
from pathlib import Path

import numpy as np
import torch

from predict import WristServo
from refit import REV, D, read, _MANIFEST
from train import GROUPS, BATCH


def stats(rows):
    fixed, future, hold = np.vstack(rows).T
    result = {}
    for name, mask in [('all', hold >= 0), ('within30', hold <= 30), ('over30', hold > 30)]:
        if not mask.any():
            continue
        result[name] = dict(n=int(mask.sum()), fixed_mm=float(fixed[mask].mean()),
                            future_mm=float(future[mask].mean()), hold_mm=float(hold[mask].mean()))
    return result


@torch.no_grad()
def run():
    clips = read(_MANIFEST)['clips']
    servo = WristServo()
    report = dict(scope='original camera head only; same test frames; replace training reference with the final RGB of the evaluated recording. Future information, diagnostic only.', clips={}, train={}, groups={})
    all_rows, training = [], []
    for group, sources in GROUPS.items():
        servo.select(group)
        part = [c for c in clips if c['source'] in sources]
        train_errors = []
        for c in part:
            if c['split'] != 'train':
                continue
            data = torch.load(Path('features') / (c['key'] + '.pt'), weights_only=True, map_location='cpu')
            x = data['tokens' if servo.full else 'z'][:c['count']].cuda()
            pred = torch.cat([servo.model(z) for z in x.split(BATCH)]).cpu().numpy()
            train_errors.append(np.linalg.norm(pred[:, :3, 3] - data['target'][:c['count'], :3, 3].numpy(), axis=1)*1000)
        training.extend(train_errors)
        report['train'][group] = float(np.concatenate(train_errors).mean())
        rows = []
        for c in part:
            if c['split'] != 'test':
                continue
            with np.load(D / (c['key']+'.npz')) as f, np.load(Path('open_loop') / (c['key']+'.npz')) as old:
                rgb, palm, gt = f['rgb'], f['palm'], f['goal']
                pred = palm @ servo.predict(rgb[-1], rgb)
                mm = np.linalg.norm(pred[:, :3, 3] - gt[:3, 3], axis=1) * 1000
                hold = np.linalg.norm(palm[:, :3, 3] - gt[:3, 3], axis=1)*1000
                row = np.c_[old['mm'], mm, hold]
            rows.append(row)
            report['clips'][c['key']] = stats([row])
            print(c['key'], report['clips'][c['key']]['all'])
        report['groups'][group] = stats(rows)
        all_rows.extend(rows)
    report['total'] = stats(all_rows)
    report['train']['total'] = float(np.concatenate(training).mean())
    print(report['total'], report['train'])
    (REV / 'future-reference-diagnostic.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    run()
