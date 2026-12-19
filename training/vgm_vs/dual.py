"""Predict both motion and absolute target position in the robot frame.

Only use this estimator with several demonstrations. A single example cannot
identify variation of the grasp position. Rotation stays with the first refit.
"""
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from prior import blend
from refit import (TRAIN, Head, batch, checked, digest, grams, groups, kernel, labels,
                   pose_descriptor, read, transforms, _MANIFEST)

CONFIG = TRAIN / 'dual.json'


def combine(motion, endpoint, std, rule):
    floor, gain, shape = rule
    radius = np.hypot(floor, gain * np.asarray(std))
    d = motion - endpoint
    u = (d / radius) ** 2
    if shape == 'sphere':
        u = u.sum(1, keepdims=True)
    # Down-weight large disagreements on axes where grasps are repeatable.
    return endpoint + d / (1 + u**2) ** (.5 if shape == 'shrink' else .25)


def fit():
    torch.backends.cuda.matmul.allow_tf32 = False
    prior = read(TRAIN / 'prior.json')
    selection = read(checked(TRAIN / 'selection.json', prior['selection_sha256']))
    params = selection['selection']['fusion']['params']
    routing = groups(read(checked(_MANIFEST, selection['dataset_sha256'])))
    rules = list(product((5, 15, 30, 45), (.5, 1., 2.), ('axis', 'sphere', 'shrink')))
    errors, refs, models = [], [], {}
    for ref, clips in routing.items():
        training = [c for c in clips if c['split'] == 'train']
        if len(training) < 2:
            continue
        head = Head(ref)
        anchor = head.state['anchor']
        _, p = batch(training)
        y = labels(training, p)
        goal = (p @ transforms(y))[:, :3, 3] * 1000
        center = goal[anchor]
        # Both heads see the same visual and pose kernel. The reference has
        # zero displacement and zero endpoint offset by construction.
        target = np.c_[goal - p[:, :3, 3] * 1000, goal - center]
        base, _ = grams(head.x, head.x, anchor, head.state['scales'])
        k = kernel(base, *params[:2])
        weights = 1 + 3 * np.exp(-(np.linalg.norm(y[:, :3], axis=1) / 25) ** 2)
        k.flat[::len(k)+1] += params[2] / weights
        coef = np.linalg.solve(k, target)
        path = TRAIN / (ref + '.dual.pt')
        torch.save(torch.tensor(coef), path)
        models[ref] = dict(center_mm=center.tolist(), sha256=digest(path))
        dev = [c for c in clips if c['split'] == 'dev']
        if not dev:
            continue
        refs.append(ref)
        obs, current = batch(dev)
        gt = labels(dev, current)
        near = np.linalg.norm(gt[:, :3], axis=1) <= 30
        if not near.any():
            raise ValueError(f'No near observations for {ref}')
        truth = (current @ transforms(gt))[:, :3, 3] * 1000
        mats, _ = grams(head.x, obs, anchor, head.state['scales'])
        out = kernel(mats, *params[:2]) @ coef
        motion = current[:, :3, 3] * 1000 + out[:, :3]
        endpoint = center + out[:, 3:]
        prior_ref = prior['priors'][ref]
        original = head.predict(obs, current)[prior['selected']['input']]
        delta = blend(current, original, prior_ref, prior['selected']['params'])
        predictions = [(current @ delta)[:, :3, 3] * 1000]
        predictions.extend(combine(motion, endpoint, prior_ref['std_mm'], rule) for rule in rules)
        mm = np.linalg.norm(np.stack(predictions) - truth, axis=2)
        errors.append(np.c_[mm.mean(1), mm[:, near].mean(1), np.quantile(mm, .95, axis=1)])
    average = np.mean(errors, axis=0)
    scores = average @ [1., 1.5, .25]
    # Keep the old head if the new choice makes the near-goal mean worse.
    eligible = np.where(average[:, 1] <= average[0, 1], scores, np.inf)
    best = int(eligible.argmin())
    record = dict(prior_sha256=digest(TRAIN / 'prior.json'), code_sha256=digest(Path(__file__)),
                  models=models, params=params, selected=([None] + rules)[best], dev_refs=refs,
                  metrics=['mean_mm', 'near_mm', 'p95_mm'], dev_before=average[0].tolist(),
                  dev_selected=average[best].tolist(), candidates=[
                      dict(rule=rule, dev=row.tolist(), score=float(score))
                      for rule, row, score in zip([None] + rules, average, scores)])
    CONFIG.write_text(json.dumps(record, indent=2, allow_nan=False))
    print(record['selected'], record['dev_before'], record['dev_selected'])


class ComparisonHead(Head):
    def __init__(self, ref):
        super().__init__(ref)
        self.config = read(CONFIG)
        prior = read(checked(TRAIN / 'prior.json', self.config['prior_sha256']))
        checked(TRAIN / 'selection.json', prior['selection_sha256'])
        self.prior = prior['priors'][ref]
        self.rule = prior['selected']
        self.dual = self.config['models'].get(ref)
        if self.dual is not None:
            path = checked(TRAIN / (ref + '.dual.pt'), self.dual['sha256'])
            self.coef = torch.load(path, weights_only=True, map_location='cpu').numpy()

    def predict(self, visual, current=None):
        out = super().predict(visual, current)
        if current is None:
            return out
        out['adapted'] = blend(current, out[self.rule['input']], self.prior, self.rule['params'])
        out['dual'] = out['adapted'].copy()
        if self.dual is not None and self.config['selected'] is not None:
            obs = visual[:3] + [pose_descriptor(current)]
            mats, _ = grams(self.x, obs, self.state['anchor'], self.state['scales'])
            est = kernel(mats, *self.config['params'][:2]) @ self.coef
            motion = current[:, :3, 3] * 1000 + est[:, :3]
            endpoint = self.dual['center_mm'] + est[:, 3:]
            pos = combine(motion, endpoint, self.prior['std_mm'], self.config['selected'])
            out['dual'][:, :3, 3] = np.einsum('nji,nj->ni', current[:, :3, :3],
                                               pos / 1000 - current[:, :3, 3])
        return out


if __name__ == '__main__':
    fit()
