"""Train and compare grasp DP camera inputs on the same observations and episode splits."""
import csv
from pathlib import Path

import numpy as np
import torch

from evaluate_wrist_paths import evaluate_seed, predict, root_xyz
from policies.common.training_contract import sha256
from policies.wrist_dp.yakancatch_left_path import load_path
from retrain_wrist_paths import MODELS
from training.wrist_dp.train_yakancatch_left_path import load_data, read, write
from train_cup_path import train


WORK = Path('/work')
LABELS = {'wrist': '手首のみ', 'gemini336': '手首＋Gemini', 'd435': '手首＋D435'}


def load_scene(root, camera):
    manifest = read(root/'manifest.json')
    if sha256(root/'windows.npz') != manifest['windows_sha256']:
        raise ValueError(f'Camera dataset checksum differs: {root}')
    with np.load(root/'windows.npz') as data:
        # The first Gemini extraction used the shorter key prefix.
        key = 'gemini' if camera == 'gemini336' and 'gemini_image' in data else camera
        keys = data['keys']
        paired = data[key+'_ns']
        stamps = data['timestamps_ns']
        feature = data[key+'_image']
    if (len(set(keys)) != len(keys) or (np.diff(paired,axis=1) <= 0).any()
            or np.abs(stamps - paired).max() > 50_000_000
            or feature.shape != (len(keys),2,512) or not np.isfinite(feature).all()):
        raise ValueError(f'Invalid paired camera data: {root}')
    return keys, stamps, paired, feature, sha256(root/'manifest.json')


def shared_data(root, source, scenes):
    manifest = read(source/'manifest.json')
    if sha256(source/'windows.npz') != manifest['windows_sha256']:
        raise ValueError(f'Wrist dataset checksum differs: {source}')
    with np.load(source/'windows.npz') as arrays:
        wrist = {k:arrays[k] for k in arrays.files}
    keep = np.ones(len(wrist['keys']), dtype=bool)
    mappings = {}
    for name, folder in scenes.items():
        keys, stamps, paired, features, digest = load_scene(folder, name)
        lookup = {key:i for i,key in enumerate(keys)}
        indices = np.array([lookup.get(key,-1) for key in wrist['keys']])
        keep &= indices >= 0
        mappings[name] = (indices, stamps, paired, features, digest)
    shared = {k:(v[keep] if k != 'blank' else v) for k,v in wrist.items()}
    for name,(indices, stamps, paired, features, _) in mappings.items():
        positions = indices[keep]
        np.testing.assert_array_equal(stamps[positions], shared['timestamps_ns'])
        shared[name+'_image'] = features[positions]
        shared[name+'_ns'] = paired[positions]
    split = {name:sorted(set(shared['episodes'][shared['split'] == name].tolist())) for name in manifest['split']}
    if not all(split.values()):
        raise ValueError(f'No shared samples in one or more splits for {root.name}')
    rows = {name:int((shared['split'] == name).sum()) for name in split}
    root.mkdir(parents=True, exist_ok=True)
    dest = root/'dataset'
    dest.mkdir(exist_ok=True)
    # np.savez embeds a reproducible archive and leaves the previous dataset intact until complete.
    with (dest/'windows.tmp').open('wb') as file:
        np.savez_compressed(file, **shared)
    (dest/'windows.tmp').replace(dest/'windows.npz')
    sources = dict(wrist=sha256(source/'manifest.json'), **{name:row[-1] for name,row in mappings.items()})
    write(dest/'manifest.json', dict(manifest, split=split, rows=rows, source_manifests=sources,
                                    windows_sha256=sha256(dest/'windows.npz')))
    return dest


def evaluate_model(root, name, cfg, models, writer):
    manifest, data, splits = load_data(cfg)
    ids = splits['test']
    truth, valid, episodes = (data[k][ids] for k in ('target','valid','episodes'))
    palms = data['palms'][ids]
    teacher = root_xyz(palms[:, -1], truth)
    seeds = cfg['sample_seeds']
    scores, paths = {}, {}
    for label, run in models.items():
        receipt = read(run/'training.json')
        checkpoint = run/'path.pt'
        digest = sha256(checkpoint)
        if receipt['checkpoint_sha256'] != digest or receipt['dataset_sha256'] != sha256(root/'dataset/manifest.json'):
            raise ValueError(f'Checkpoint or dataset changed for {name}/{label}')
        model = load_path(checkpoint)
        visual = data['image'][ids]
        if model.scene_camera:
            visual = np.concatenate((visual,data[model.scene_camera+'_image'][ids]),axis=-1)
        paths[label] = predict(model, visual, palms, seeds)
        predicted_xyz = root_xyz(palms[:, -1], paths[label][0])
        for index, horizon in np.argwhere(valid):
            expected, prediction = teacher[index,horizon], predicted_xyz[index,horizon]
            writer.writerow([name,label,data['keys'][ids[index]],episodes[index],data['timestamps_ns'][ids[index],-1],
                             100*(horizon+1),*expected,*prediction,np.linalg.norm(prediction-expected)*1000])
        scores[label] = dict(epoch=receipt['epoch'],checkpoint_sha256=digest,
                             test={str(seed):evaluate_seed(path,truth,valid,episodes)
                                   for seed,path in zip(seeds,paths[label],strict=True)})
        print(name,label,'test first XYZ RMSE [mm]',scores[label]['test'][str(seeds[0])]['first']['position_mm']['rmse'],flush=True)
    np.savez_compressed(root/'test_predictions.npz', keys=data['keys'][ids], episodes=episodes,
                        observed_ns=data['timestamps_ns'][ids,-1], target_ns=data['target_ns'][ids],
                        palms=palms, valid=valid, teacher_local=truth, seeds=seeds,
                        **{label+'_local':path for label,path in paths.items()})
    summary = dict(split=manifest['split'],rows=manifest['rows'],seeds=seeds,models=scores,
                   dataset_sha256=sha256(root/'dataset/manifest.json'))
    write(root/'evaluation.json',summary)
    return summary


def write_report(out, summaries):
    lines = ['# 把持接近DPのカメラ比較', '',
             'モデルごとに同一エピソード・同一の観測時刻で学習と採点を行った。外部RGBは手首時刻とのずれが各50 ms以内の2枚を使い、掌と予測軌道の基準は最新の手首観測に合わせた。表は実機と同じseed 156。', '',
             '| 対象 | カメラ | テスト本数 / 観測数 | 0.1秒先 位置RMSE mm | 全点 位置RMSE mm | 全点 回転RMSE ° |',
             '|---|---|---:|---:|---:|---:|']
    for name, summary in summaries.items():
        sample = f"{len(summary['split']['test'])} / {summary['rows']['test']}"
        for label,model in summary['models'].items():
            row = model['test'][str(summary['seeds'][0])]
            a,b,c = (row[scope][metric]['rmse'] for scope,metric in
                     [('first','position_mm'),('all','position_mm'),('all','rotation_deg')])
            lines.append(f'| {name} | {LABELS[label]} | {sample} | {a:.2f} | {b:.2f} | {c:.2f} |')
    lines.extend(['', '記録上の掌軌道を採点した。実機での把持成功率は未計測。',
                  '比較可能なエピソードの一覧と全seedの結果は `summary.json`。予測点ごとの位置誤差は `predictions.csv`。'])
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    torch.set_num_threads(2)
    out = WORK/'comparison'
    out.mkdir(exist_ok=True)
    gemini = read(WORK/'gemini_coverage.json')['models']
    d435 = read(WORK/'d435/d435_coverage.json')['models']
    summaries = {}
    with (out/'predictions.csv').open('w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['target','cameras','observation','episode','wrist_ns','horizon_ms',
                         'gt_x','gt_y','gt_z','pred_x','pred_y','pred_z','error_mm'])
        for name, (side, source, _) in MODELS.items():
            scenes = {}
            if name in gemini:
                scenes['gemini336'] = WORK/name/'dataset'
            if name in d435:
                scenes['d435'] = WORK/'d435'/name/'dataset'
            if not scenes:
                continue
            root = out/name
            dataset = shared_data(root,Path(source),scenes)
            baseline = Path('/sadocomplete')/f'{name}-relative-20261207-path.pt'
            base = torch.load(baseline,map_location='cpu',weights_only=True)['config']
            models = {}
            for label in ('wrist',*scenes):
                run = root/label
                run.mkdir(exist_ok=True)
                config_path = run/'config.json'
                cfg = dict(base, grasp_side=side, dataset=str(dataset),run=str(run/'training'),
                           preparer=str(Path(__file__).with_name('prepare_gemini_grasp_paths.py')),
                           scene_camera=None if label == 'wrist' else label)
                if not config_path.exists():
                    write(config_path,cfg)
                print('Training',name,label,flush=True)
                train(config_path)
                models[label] = run/'training'
            summaries[name] = evaluate_model(root,name,cfg,models,writer)
            write(out/'summary.json',summaries)
            write_report(out,summaries)


if __name__ == '__main__':
    main()
