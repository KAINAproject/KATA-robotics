"""Train wrist vision + bowl XYZ and its image-only control, then score held-out approaches."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

from evaluate_wrist_paths import describe, evaluate_seed, predict, root_xyz, scores
from policies.common.training_contract import sha256
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM
from policies.wrist_dp.yakancatch_left_path import load_path
from train_cup_path import train
from training.wrist_dp.train_yakancatch_left_path import errors, load_data, read, write

WORK = Path('/work')
SOURCE = Path('/source')
PARENT = Path('/parent')
ARMS = ('right', 'left')
WRIST_INPUTS = {
    'kata-cup-wrist-rgb-d435-xyz-v1': ('rgb', 'rectified_rgb', 'prepare_cup_relative_position.py'),
    'kata-cup-wrist-mask-d435-xyz-v1': ('mask', 'rectified_binary_cup_mask', 'prepare_masked_cup_position.py'),
}


def experiments(wrist):
    return {wrist+'_xyz': 'training', wrist+'_only': 'wrist-only-training'}


def baseline(side):
    receipt = read(PARENT/(side+'-cup')/'d435/training/training.json')
    cfg = receipt['config']
    path = Path('/sadocomplete') / (side+'-cup-d435-2s-20261207-path.pt')
    if sha256(path) != receipt['checkpoint_sha256'] or cfg['horizon'] != 20 or cfg['scene_camera'] != 'd435':
        raise ValueError(f'Unexpected two-second comparison checkpoint for {side}')
    return path


def fit(side):
    root = WORK / (side+'-cup')
    reference = baseline(side)
    saved = torch.load(reference, map_location='cpu', weights_only=True)
    meta = read(root/'dataset/manifest.json')
    wrist, encoding, preparer = WRIST_INPUTS[meta['schema']]
    cfg = {key: saved['config'][key] for key in (
        'profile', 'grasp_side', 'horizon', 'epochs', 'batch_size', 'learning_rate', 'seed', 'unet_dims',
        'diffusion_steps', 'ddim_ticks', 'sample_seeds', 'step_ns', 'training_radius_m', 'selection')}
    if cfg['profile'] != meta['profile'] or cfg['grasp_side'] != side:
        raise ValueError('Dataset and comparison model differ')
    for label, folder in experiments(wrist).items():
        settings = dict(cfg, observation_pose=BOWL_IN_PALM, wrist_encoding=encoding,
                        ablate_bowl_position=(label == wrist+'_only'), velocity_decay=0., scene_camera=None,
                        dataset=str(root/'dataset'), run=str(root/folder), supervision=meta['supervision'],
                        preparer=str(SOURCE/'training'/preparer),
                        baseline_checkpoint=str(reference), baseline_checkpoint_sha256=sha256(reference),
                        observation=meta['observation'])
        config = root / (label+'.json')
        if config.exists() and settings != read(config):
            raise ValueError(f'Existing {label} configuration differs')
        write(config, settings)
        print(f'Training {side} {label} on {meta["rows"]}', flush=True)
        train(config)


def overlap_mm(paths, palms, timestamps, ticks, episodes, valid, target_ns, step_ns):
    """Compare the two forecasts of the same physical instant in consecutive wrist windows."""
    xyz = root_xyz(palms[:, -1], paths)
    discrepancies = []
    for i in range(1, len(paths)):
        prev = i - 1
        gap = timestamps[i] - timestamps[prev]
        if episodes[i] != episodes[prev] or ticks[i] != ticks[prev] + 1 or not 75e6 <= gap <= 125e6:
            continue
        target = timestamps[i] + step_ns
        if not valid[i, 0] or target_ns[i, 0] != target:
            continue
        # Both sides of this interpolation must be real teacher-labeled waypoints.
        index = (target - timestamps[prev]) / step_ns - 1
        low, high = int(np.floor(index)), int(np.ceil(index))
        if not valid[prev, [low, high]].all() or target_ns[prev, high] != timestamps[prev] + (high+1)*step_ns:
            continue
        previous = xyz[prev, low] + (index-low) * (xyz[prev, high] - xyz[prev, low])
        discrepancies.append(1000 * np.linalg.norm(xyz[i, 0] - previous))
    return describe(np.asarray(discrepancies)) if discrepancies else {'count': 0}


def evaluate(side):
    root = WORK / (side+'-cup')
    wrist, encoding, _ = WRIST_INPUTS[read(root/'dataset/manifest.json')['schema']]
    cfg = read(root/(wrist+'_xyz.json'))
    meta, data, splits = load_data(cfg)
    ids = splits['test']
    parent = PARENT / (side+'-cup') / 'dataset'
    if (sha256(parent/'manifest.json') != meta['parent_manifest_sha256']
            or sha256(parent/'windows.npz') != meta['parent_windows_sha256']):
        raise ValueError('Source windows for comparison changed')
    with np.load(parent/'windows.npz') as original:
        for field in ('keys', 'episodes', 'source_key', 'timestamps_ns', 'target_ns', 'split', 'valid', 'target'):
            np.testing.assert_array_equal(data[field], original[field][data['parent_row']])
    test_keys = set(data['source_key'][ids])
    if (test_keys & set(data['source_key'][splits['train']]) or test_keys & set(data['source_key'][splits['dev']])
            or set(data['source_key'][splits['dev']]) & set(data['source_key'][splits['train']])):
        raise ValueError('Source recording reused across episode splits')
    reference = baseline(side)
    test = {k: data[k][ids] for k in ('keys', 'episodes', 'source_key', 'palms', 'target', 'target_ns', 'valid',
                                       'terminal', 'timestamps_ns', 'tick', 'image', 'bowl_xyz_m', 'd435_ns')}
    landmarks = Path('/cup-data') / (side+'_hand') / 'manifest.json'
    if sha256(landmarks) != read(parent/'manifest.json')['input_sha256']:
        raise ValueError('Grasp landmarks do not match the source demonstrations')
    grasp_points = {row['source_key']:row['grasp_anchor_xyz_m']
                    for group in read(landmarks)['splits'].values() for row in group}
    grasp_xyz = np.asarray([grasp_points[key] for key in test['source_key']])
    test['distance_to_taught_grasp_m'] = np.linalg.norm(test['palms'][:, -1, :3, 3] - grasp_xyz, axis=1)
    entry_radius = read(SOURCE/'library/profiles/sadocomplete.json')['grasp_control']['entry_radius_m']
    close = test['distance_to_taught_grasp_m'] <= entry_radius
    teacher_xyz = root_xyz(test['palms'][:, -1], test['target'])
    end_row, end_step = np.nonzero(test['terminal'] & test['valid'])
    np.testing.assert_allclose(teacher_xyz[end_row, end_step], grasp_xyz[end_row], atol=5e-5, rtol=0)
    result, short, predictions = {}, {}, {}
    seeds, valid, episodes = cfg['sample_seeds'], test['valid'], test['episodes']
    for label, path in [('sadocomplete', reference), *[(k, root/f/'path.pt') for k, f in experiments(wrist).items()]]:
        model = load_path(path)
        digest = sha256(path)
        if model.horizon != cfg['horizon'] or model.grasp_side != side:
            raise ValueError('Incorrect action horizon or grasp hand')
        if label == 'sadocomplete':
            if digest != cfg['baseline_checkpoint_sha256'] or model.scene_camera != 'd435':
                raise ValueError('Incorrect reference model')
            epoch = torch.load(path, map_location='cpu', weights_only=True)['epoch']
            features = np.concatenate((data['baseline_wrist_image'][ids], data['baseline_d435_image'][ids]), axis=-1)
            paths = predict(model, features, test['palms'], seeds)
        else:
            receipt = read(path.parent/'training.json')
            if (digest != receipt['checkpoint_sha256'] or sha256(root/(label+'.json')) != receipt['config_sha256']
                    or sha256(root/'dataset/manifest.json') != receipt['dataset_sha256']
                    or receipt['identity']['rows'] != meta['rows'] or receipt['identity']['split'] != meta['split']
                    or model.observation_pose != BOWL_IN_PALM or model.state_dim != 3 or model.image_dim != 512
                    or receipt['config']['wrist_encoding'] != encoding
                    or model.velocity_decay or model.ablate_bowl_position != (label == wrist+'_only')):
                raise ValueError('Incorrect fitted model or evaluation inputs')
            epoch = receipt['epoch']
            paths = predict(model, test['image'], test['palms'], seeds, bowl_xyz=test['bowl_xyz_m'])
        if paths.shape != (len(seeds), len(ids), model.horizon, 6) or not np.isfinite(paths).all():
            raise ValueError('Invalid decoded paths')
        metrics = {}
        for seed, draw in zip(seeds, paths, strict=True):
            metrics[str(seed)] = stats = evaluate_seed(draw, test['target'], valid, episodes)
            pos, rot = errors(draw, test['target'])
            stats['preclosure'] = scores(pos, rot, test['terminal'] & valid)
            stats['inside_entry_radius_first'] = scores(pos[:, 0], rot[:, 0], close & valid[:, 0])
            stats['inside_entry_radius_all'] = scores(pos, rot, close[:, None] & valid)
            stats['first_xyz_rmse_mm_by_episode'] = {
                str(e): describe(pos[episodes == e, 0])['rmse'] for e in np.unique(episodes)}
            stats['overlap_mm'] = overlap_mm(draw, test['palms'], test['timestamps_ns'][:, -1], test['tick'],
                                             episodes, valid, test['target_ns'], cfg['step_ns'])
        spread = np.concatenate([1000*np.linalg.norm(a[:, 0, :3]-b[:, 0, :3], axis=-1)
                                 for a, b in combinations(paths, 2)])
        first = metrics[str(seeds[0])]
        short[label] = dict(epoch=epoch, checkpoint=str(path), sha256=digest,
                            first_xyz_mm=first['first']['position_mm']['rmse'],
                            all_xyz_mm=first['all']['position_mm']['rmse'],
                            preclosure_xyz_mm=first['preclosure']['position_mm']['rmse'],
                            near_first_xyz_mm=first['inside_entry_radius_first']['position_mm']['rmse'],
                            near_all_xyz_mm=first['inside_entry_radius_all']['position_mm']['rmse'],
                            all_rotation_deg=first['all']['rotation_deg']['rmse'],
                            first_rotation_deg=first['first']['rotation_deg']['rmse'],
                            first_xyz_p95_mm=first['first']['position_mm']['p95'],
                            overlap_xyz_mm=first['overlap_mm'].get('rmse'), first_seed_spread_mm=describe(spread)['rmse'])
        result[label] = dict(summary=short[label], by_seed=metrics, first_point_pairwise_seed_mm=describe(spread))
        predictions[label] = paths
    out = root/'evaluation'
    out.mkdir(exist_ok=True)
    archive = out/'predictions.npz'
    with archive.with_suffix('.tmp').open('wb') as handle:
        np.savez_compressed(handle, **{k: v for k, v in test.items() if k != 'image'}, **predictions, seeds=seeds)
    archive.with_suffix('.tmp').replace(archive)
    write(out/'metrics.json', dict(protocol='paired causal recorded observations, teacher re-anchored each window',
          seeds=seeds, split=meta['split'], rows=meta['rows'], checkpoint_selection='development only',
          observation=meta['observation'], entry_radius_m=entry_radius, near_windows=int(close.sum()),
          models=result, predictions_sha256=sha256(archive),
          dataset_sha256=sha256(root/'dataset/manifest.json'), release_gate='not_assessed'))
    print(side, short, flush=True)
    return dict(rows=meta['rows'], parent_rows=meta['parent_rows'], episodes={k:len(v) for k,v in meta['split'].items()},
                removed_episodes={k:sorted(set(v)-set(meta['split'][k])) for k,v in meta['parent_split'].items()},
                d435_age_ms_p50_p95_max=meta['d435_age_ms_p50_p95_max'], entry_radius_m=entry_radius,
                near_windows=int(close.sum()), models=short)


if __name__ == '__main__':
    torch.set_num_threads(2)
    if sys.argv[1:] == ['train'] or (len(sys.argv) == 3 and sys.argv[1] == 'train' and sys.argv[2] in ARMS):
        for side in (sys.argv[2:] or ARMS):
            fit(side)
    elif sys.argv[1:] == ['evaluate']:
        results = {side: evaluate(side) for side in ARMS}
        wrist, _, _ = WRIST_INPUTS[read(WORK/'right-cup/dataset/manifest.json')['schema']]
        seeds = read(WORK/'right-cup'/(wrist+'_xyz.json'))['sample_seeds']
        comparison = {}
        if wrist == 'mask':
            previous = read(WORK/'rgb-comparison.json')
            if seeds != previous['sample_seeds']:
                raise ValueError('Different sampling seeds in the two experiments')
            for side, current in results.items():
                old = previous['sides'][side]
                if any(current[k] != old[k] for k in ('rows', 'episodes', 'entry_radius_m', 'near_windows')):
                    raise ValueError('Different held-out scoring populations')
                if current['models']['sadocomplete']['sha256'] != old['models']['sadocomplete']['sha256']:
                    raise ValueError('Different reference policies')
                current['previous_rgb_models'] = {k:old['models'][k] for k in ('rgb_xyz', 'rgb_only')}
            comparison['previous_rgb_results'] = {k:previous[k] for k in ('source', 'sha256')}
        write(WORK/'results.json', dict(sides=results, sample_seeds=seeds, **comparison,
              primary_metric_seed=156, units='3D Euclidean position RMSE in millimetres, SO(3) rotation RMSE in degrees',
              parent_source=str(PARENT), code_sha256={str(p):sha256(p) for p in [
                  Path(__file__), SOURCE/'training/evaluate_wrist_paths.py', SOURCE/'scripts/train-cup-relative-position']},
              robot_commands_sent=False))
    else:
        raise SystemExit('Expected train or evaluate')
