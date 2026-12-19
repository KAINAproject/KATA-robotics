"""Evaluate the selected cup paths and deployed stereo policy on the same held-out observations."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.native_contract import prepare_jpeg_bytes
from policies.wrist_dp.native_model import load_policy, model_inputs, predict_actions
from policies.wrist_dp.yakancatch_left_path import load_path
from training.wrist_dp.train_yakancatch_left_path import errors
from cup_path import DATA, WORK, checked, read, write

ORIGINAL_SHA256 = {
    "right": "3c1d1855c683452c907be5789fdfff9c2b70e0527ebed10d3c31b24f9fa55a71",
    "left": "95a799b055c13d33602480fc372f380b040363d68964eb0fd4d481dc400f37e1",
}


def metrics(prediction, targets, valid):
    position, angle = errors(prediction, targets)
    def summarize(values):
        return dict(rmse=float(np.sqrt(np.mean(values**2))), median=float(np.median(values)),
                    p95=float(np.percentile(values, 95)))
    return {label:dict(count=len(position[mask]), position_mm=summarize(position[mask]),
                       rotation_deg=summarize(angle[mask])) for label,mask in
            [('first', valid & (np.arange(10) == 0)), ('all_valid', valid)]}


@torch.inference_mode()
def legacy_paths(side, data, ids):
    hand = ('right', 'left').index(side)
    root = DATA/(side+'_hand')
    manifest = read(root/'manifest.json')
    originals = {row['source_key']:row for row in manifest['splits']['val']}
    with ExitStack() as stack:
        archives = {key:stack.enter_context(ZipFile(checked(root/row['jpeg_path'], row['jpeg_sha256'])))
                    for key,row in originals.items()}
        dataset = Path('/original-policy')/side/'training/checkpoint'
        checked(dataset/'policy.pt', ORIGINAL_SHA256[side])
        legacy, meta = load_policy(dataset)
        legacy.num_inference_steps = 8
        noise = torch.randn((1,24,38), device='cuda', generator=torch.Generator(device='cuda').manual_seed(42))
        kin = TablePinocchioIK(np.eye(4))
        result = []
        for group in range(0, len(ids), 4):
            idx = ids[group:group+4]
            examples = []
            for key,tick in zip(data['source_key'][idx], data['tick'][idx], strict=True):
                zipfile = archives[key]
                examples.append([[prepare_jpeg_bytes(zipfile.read(f'{i:06}_{c}.jpg'), meta['preprocessing'])
                                  for c in (0,1)] for i in (tick-1,tick)])
            obs = model_inputs(torch.from_numpy(data['joints'][idx]).float(), torch.from_numpy(np.array(examples)), 'cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                actions = predict_actions(legacy, obs, noise.expand(len(idx),-1,-1)).float().cpu().numpy()
            for action in actions:
                world = np.stack([kin.forward(q)[hand] for q in action[:11]])
                local = np.linalg.inv(world[0]) @ world[1:]
                result.append(np.column_stack([local[:,:3,3], Rotation.from_matrix(local[:,:3,:3]).as_rotvec()]))
        return np.stack(result)


@torch.inference_mode()
def evaluate(side):
    root = WORK/side
    config = read(root/'config.json')
    training = read(root/'training/training.json')
    model = load_path(checked(root/'training/path.pt', training['checkpoint_sha256']))
    meta = read(root/'dataset/manifest.json')
    with np.load(checked(root/'dataset/windows.npz', meta['windows_sha256'])) as file:
        data = dict(file)
    ids = np.flatnonzero(data['split']=='test')
    assert set(data['episodes'][ids]) == set(meta['split']['test'])
    truth, valid = data['target'][ids], data['valid'][ids]
    assert valid[:,0].all()
    seeds = config['sample_seeds']
    runs = []
    for seed in seeds:
        predictions = []
        for idx in np.array_split(ids, max(1,(len(ids)+31)//32)):
            features = torch.as_tensor(data['image'][idx], device='cuda')
            state = torch.as_tensor(model.state_features(data['palms'][idx]), device='cuda')
            # Production reuses the same noise realization separately for each observation.
            noise = torch.randn((1,10,6), generator=torch.Generator().manual_seed(seed)).cuda()
            predictions.extend(model.sample_with_noise(features, state, noise.expand(len(idx),-1,-1)).cpu().numpy())
        runs.append(np.stack(predictions))
    previous = legacy_paths(side, data, ids)
    scores = {label:metrics(pred,truth,valid) for label,pred in
              [('retrained',runs[0]), ('original_stereo',previous), ('hold_current',np.zeros_like(truth))]}
    if model.velocity_decay:
        test_states = torch.as_tensor(model.state_features(data['palms'][ids]), device='cuda')
        scores['recent_motion_only'] = metrics(model.motion_prior(test_states).cpu().numpy(), truth, valid)
    out = root/'evaluation'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'test_predictions.npz', keys=data['keys'][ids], episodes=data['episodes'][ids],
                        predicted=runs, seeds=seeds, original=previous, target=truth, valid=valid)
    summary = dict(side=side, checkpoint_sha256=training['checkpoint_sha256'], selected_epoch=training['epoch'],
                   episodes=meta['split'], windows=meta['rows'], max_training_joint_bracket_ms=meta['max_training_joint_bracket_ms'],
                   scoring='100 ms first waypoint; valid future points through preclose; SE(3) relative to measured palm',
                   original='deployed original 20 joint targets, seed 42; FK of targets 1:11 relative to target 0',
                   seed=seeds[0], scores=scores, additional_seeds={str(s):metrics(p,truth,valid) for s,p in zip(seeds[1:],runs[1:])})
    write(out/'summary.json', summary)
    print(side, json.dumps(scores,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side', choices=['left','right'])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    evaluate(parser.parse_args().side)
