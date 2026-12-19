"""Join Gemini color from checked source MCAPs to existing grasp path windows."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from rosbags.rosbag2 import Reader
import torch

from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from policies.common.training_contract import sha256
from policies.wrist_dp.anchor_grasp_io import RELATIVE_PALM
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
from policies.wrist_dp.yakancatch_left_path import gemini_rgb_features
from retrain_wrist_paths import MODELS
from training.wrist_dp.train_yakancatch_left_path import read, write


WORK = Path('/work')
RECORDINGS = Path('/recordings')
ENCODER = Path('/encoder')
TOPICS = {'gemini336': '/kaina/camera/gemini336/color', 'd435': '/camera/center/rgb'}
MAX_SKEW_NS = 50_000_000


def recordings(name, manifest, windows):
    if name.endswith('-cup'):
        provenance = {row['source_key']: row['source_mcap_sha256']
                      for rows in manifest['original'].values() for row in rows}
        for episode in np.unique(windows['episodes']):
            ids = np.flatnonzero(windows['episodes'] == episode)
            source, = np.unique(windows['source_key'][ids])
            session, index = source.split('/')[-2:]
            segment, = [row for row in read(RECORDINGS/session/'manifest.json')['segments']
                        if row['episode_index'] == int(index)]
            yield session, segment['name'], provenance[source], ids
    else:
        session = 'yakancatch' if name == 'kettle' else 'chakincatch'
        for segment in read(RECORDINGS/session/'manifest.json')['segments']:
            ids = np.flatnonzero(windows['episodes'] == segment['episode_index'])
            if ids.size:
                yield session, segment['name'], manifest['raw_sha256'][segment['name']], ids


def match(stamps, frames):
    if not len(frames):
        return np.full(stamps.shape, -1)
    after = np.searchsorted(frames, stamps).clip(0, len(frames)-1)
    before = (after - 1).clip(0)
    closest = np.where(abs(frames[before]-stamps) < abs(frames[after]-stamps), before, after)
    return np.where(abs(frames[closest]-stamps) <= MAX_SKEW_NS, closest, -1)


def acquire(session, segment, expected_sha, wants, visual, config, topic):
    path = RECORDINGS/session/segment
    bag_file, = path.glob('*.mcap')
    if sha256(bag_file) != expected_sha:
        raise ValueError(f'Recording digest changed for {session}/{segment}')
    stamps, payloads = [], []
    with Reader(path) as bag:
        cameras = [channel for channel in bag.connections if channel.topic == topic]
        if not cameras:
            return np.zeros(len(wants), dtype=bool), None, None
        camera, = cameras
        for _, stamp, payload in bag.messages([camera], start=int(wants.min())-MAX_SKEW_NS,
                                               stop=int(wants.max())+MAX_SKEW_NS+1):
            stamps.append(stamp)
            payloads.append(payload)
    stamps = np.asarray(stamps, dtype=np.int64)
    if (np.diff(stamps) <= 0).any():
        raise ValueError(f'Gemini recording clock is out of order in {session}/{segment}')
    matches = match(wants, stamps)
    # Keep two distinct camera observations and retain the wrist clock as the action anchor.
    keep = (matches >= 0).all(axis=1) & (matches[:,0] < matches[:,1])
    indices, inverse = np.unique(matches[keep], return_inverse=True)
    if not len(indices):
        return keep, None, None
    codec = Ros2CdrCodec()
    batches = []
    for first in range(0, len(indices), 16):
        jpegs = [bytes(codec.deserialize_compressed_image(payloads[i])['data'])
                 for i in indices[first:first+16]]
        batches.append(gemini_rgb_features(visual, config, jpegs).cpu().numpy())
    features = np.concatenate(batches)
    return keep, stamps[matches[keep]], features[inverse].reshape(-1,2,512)


def complete(name, manifest, data, matched, features, *, work, camera):
    keep = np.all(matched > 0, axis=1)
    rows = {split: int(((data['split'] == split) & keep).sum()) for split in manifest['split']}
    splits = {split: sorted(set(data['episodes'][(data['split'] == split) & keep].tolist()))
              for split in manifest['split']}
    coverage = dict(windows=rows, episodes=splits, original_windows=manifest['rows'],
                    original_episodes=manifest['split'])
    print(name, camera, 'coverage', rows, {key:len(ids) for key,ids in splits.items()}, flush=True)
    if not all(rows.values()):
        return coverage, False
    root = work/name
    dataset = root/'dataset'
    dataset.mkdir(parents=True, exist_ok=True)
    source = Path(MODELS[name][1])
    source_manifest = sha256(source/'manifest.json')
    with (dataset/'windows.tmp').open('wb') as file:
        np.savez_compressed(file, **{key:(value[keep] if key != 'blank' else value) for key,value in data.items()},
                            **{camera+'_image':features[keep], camera+'_ns':matched[keep]})
    (dataset/'windows.tmp').replace(dataset/'windows.npz')
    write(dataset/'manifest.json', dict(manifest, rows=rows, split=splits, scene_camera=camera,
          scene_camera_contract=dict(topic=TOPICS[camera], timestamp='MCAP log_ns', max_skew_ns=MAX_SKEW_NS,
                      encoder_sha256=manifest['encoder_sha256'], source_manifest_sha256=source_manifest,
                      largest_skew_ns=int(np.abs(matched[keep]-data['timestamps_ns'][keep]).max()),
                      encoding='RGB, 512x512 INTER_AREA, frozen Gemini branch of UMI vision encoder'),
          windows_sha256=sha256(dataset/'windows.npz'), original_coverage=coverage))
    side = MODELS[name][0]
    baseline = Path('/sadocomplete')/f'{name}-relative-20261207-path.pt'
    saved = torch.load(baseline, map_location='cpu', weights_only=True)
    config = dict(saved['config'], grasp_side=side, observation_pose=RELATIVE_PALM, scene_camera=camera,
                  dataset=str(dataset), run=str(root/'training'), preparer=__file__,
                  baseline_checkpoint=str(baseline), baseline_checkpoint_sha256=sha256(baseline),
                  baseline_epoch=saved['epoch'])
    write(root/'config.json', config)
    return coverage, True


def main():
    torch.set_num_threads(2)
    camera = 'd435' if sys.argv[1:] == ['--d435'] else 'gemini336'
    work = WORK/'d435' if camera == 'd435' else WORK
    if any(work.glob('*/training/path.pt')) or (WORK/'comparison').exists():
        raise FileExistsError('Use a new directory to prepare an already trained run')
    work.mkdir(exist_ok=True)
    visual, config = load_umi_encoder(ENCODER, 'cuda')
    encoder_sha = sha256(ENCODER/'policy.pt')
    sources = defaultdict(list)
    data = {}
    for name, (_, dataset, _) in MODELS.items():
        path = Path(dataset)
        manifest = read(path/'manifest.json')
        if (manifest['encoder_sha256'] != encoder_sha
                or manifest['windows_sha256'] != sha256(path/'windows.npz')):
            raise ValueError(f'Source features changed for {name}')
        with np.load(path/'windows.npz') as arrays:
            windows = {k:arrays[k] for k in arrays.files}
        photo_stamps = windows['timestamps_ns']
        data[name] = manifest, windows, np.zeros_like(photo_stamps), np.zeros((*photo_stamps.shape,512),np.float32)
        for session, segment, digest, ids in recordings(name, manifest, windows):
            sources[session, segment, digest].append((name, ids, photo_stamps[ids]))
    for (session, segment, digest), jobs in sorted(sources.items()):
        wants = np.concatenate([stamps for _,_,stamps in jobs])
        keep, stamps, image = acquire(session, segment, digest, wants, visual, config, TOPICS[camera])
        offset = 0
        for name, ids, _ in jobs:
            merge = slice(offset, offset + len(ids))
            selected = ids[keep[merge]]
            if selected.size:
                begin = int(keep[:offset].sum())
                end = begin + len(selected)
                data[name][2][selected] = stamps[begin:end]
                data[name][3][selected] = image[begin:end]
            offset += len(ids)
        print(session, segment, f'{keep.sum()}/{keep.size} paired', flush=True)
    results = {name: complete(name, *record, work=work, camera=camera) for name,record in data.items()}
    models = [name for name,(_, ready) in results.items() if ready]
    coverage_file = 'd435_coverage.json' if camera == 'd435' else 'gemini_coverage.json'
    write(work/coverage_file, dict(models=models, coverage={name:r[0] for name,r in results.items()}))


if __name__ == '__main__':
    main()
