"""Join causal D435 bowl measurements and rectified wrist RGB to the recorded cup approach windows."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from rosbags.rosbag2 import Reader

from geometry import Camera
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kata.d435_sam3 import Sam3CupMask
from kata.detection import NoTarget
from kata.modules import read, write
from kata.operator_observation import camera_mount
from policies.common.training_contract import sha256
from policies.reference_replay.pick_place_vision import localize_cup
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
from policies.wrist_dp.ee_mask_resnet import precision_context
from policies.wrist_dp.yakancatch_left_path import bowl_in_latest_palm, gemini_rgb_features

RECORDINGS = Path('/recordings')
REFERENCE = Path('/reference')
ENCODER = Path('/encoder')
SOURCE = Path('/source')
PARENT = Path('/parent')
WORK = Path('/work')
COLOR = '/camera/center/rgb'
DEPTH = '/camera/center/depth/image_raw'
MAX_AGE_NS = 50_000_000
SAM3_SHA256 = '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e'
digest = lru_cache(maxsize=None)(sha256)


@torch.inference_mode()
def wrist_rgb_features(visual, config, name, bgr_frames):
    rgb = [cv2.cvtColor(cv2.resize(frame, (512, 512), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB) for frame in bgr_frames]
    tensor = torch.as_tensor(np.stack(rgb), device='cuda').permute(0, 3, 1, 2).float().div_(255)
    with precision_context(config):
        features = visual.key_model_map[name](visual.key_transform_map[name](tensor))
    return features.float().cpu().numpy()


def causal_matches(wrist_ns, frame_ns):
    """Each wrist image gets the most recent D435 exposure received by that tick."""
    if not len(frame_ns):
        return np.full(wrist_ns.shape, -1, dtype=np.int64)
    idx = frame_ns.searchsorted(wrist_ns, side='right') - 1
    valid = (idx >= 0) & (wrist_ns - frame_ns[idx.clip(0)] <= MAX_AGE_NS)
    return np.where(valid, frame_ns[idx.clip(0)], -1)


def observations(bag, codec, session, side, wrist_ns):
    wrist = session['cameras']['wrist_' + side]
    topics = {conn.topic: conn for conn in bag.connections}
    wrist_frames, colors = {}, {}
    wanted = set(wrist_ns.ravel().tolist())
    interval = dict(start=min(wanted) - MAX_AGE_NS, stop=max(wanted) + 1)
    for conn, ns, raw in bag.messages([topics[wrist['rgb_topic']], topics[COLOR]], **interval):
        if conn.topic != COLOR and ns not in wanted:
            continue
        msg = codec.deserialize_compressed_image(raw)
        if 'jpeg' not in msg['format'].lower():
            raise ValueError(f'Unexpected JPEG format on {conn.topic}')
        if conn.topic == COLOR:
            if ns in colors:
                raise ValueError('Repeated D435 color timestamp')
            colors[ns] = msg
        else:
            if ns in wrist_frames or msg['frame_id'] != wrist['frame_id']:
                raise ValueError(f'Invalid {side} wrist frame at {ns}')
            wrist_frames[ns] = msg['data']
    if wanted != wrist_frames.keys():
        raise ValueError(f'Missing source wrist frames for {side}')
    matches = causal_matches(wrist_ns, np.array(sorted(colors), dtype=np.int64))
    usable = (matches >= 0).all(axis=1) & (matches[:, 0] < matches[:, 1])
    required = set(matches[usable].ravel().tolist())
    calibration = session['cameras']['d435']['calibration']
    intr = calibration['color_intrinsics']
    captures = {}
    for conn, ns, raw in bag.messages([topics[DEPTH]], **interval):
        if ns not in required:
            continue
        depth = codec.typestore.deserialize_cdr(raw, conn.msgtype)
        stamp = depth.header.stamp
        if (ns in captures or depth.encoding.lower() not in ('16uc1', 'mono16') or depth.is_bigendian
                or (depth.width, depth.height) != (intr['width'], intr['height'])
                or stamp.sec * 1_000_000_000 + stamp.nanosec != colors[ns]['stamp_ns']):
            raise ValueError(f'Invalid aligned D435 exposure at {ns}')
        captures[ns] = dict(color=colors[ns]['data'], depth_z16=depth.data, depth_stride=depth.step,
                            width=depth.width, height=depth.height, calibration=calibration,
                            depth_scale=calibration['depth_scale'])
    if required != captures.keys():
        raise ValueError('A selected color exposure is missing its aligned depth')
    return wrist_frames, captures, matches, usable


def join_episode(path, session, side, wrist_ns, ids, detector, camera, mount, planning, visual, config):
    with Reader(path) as bag:
        wrists, captures, matches, timely = observations(bag, Ros2CdrCodec(), session, side, wrist_ns)
    locations, rejected = {}, Counter()
    anchor = 'right_cup' if side == 'right' else 'handover_cup'
    for stamp, frame in captures.items():
        mask, _ = detector.detect(frame)
        try:
            poses, _ = localize_cup(frame, mount, planning, handover=side == 'left', cup_mask=mask)
        except NoTarget as exc:
            rejected[str(exc)] += 1
            continue
        except ValueError as exc:
            # A recorded table can be occluded. Corrupt exposures and unexpected errors must surface.
            if not str(exc).startswith(('D435: insufficient tabletop depth', '天板平面')):
                raise
            rejected[str(exc)] += 1
            continue
        locations[stamp] = poses[anchor][:3, 3]
    keep = timely & np.isin(matches, list(locations)).all(axis=1)
    wrists_used, w_inverse = np.unique(wrist_ns[keep], return_inverse=True)
    d435_used, d_inverse = np.unique(matches[keep], return_inverse=True)
    name = 'wrist_' + side
    rgb_features, baseline_features = [], []
    hand = ('right', 'left').index(side)
    for start in range(0, len(wrists_used), 12):
        frames = [camera.decode(wrists[t], hand) for t in wrists_used[start:start+12]]
        rgb_features.extend(wrist_rgb_features(visual, config, name, frames))
    for start in range(0, len(d435_used), 12):
        jpegs = [captures[t]['color'] for t in d435_used[start:start+12]]
        baseline_features.extend(gemini_rgb_features(visual, config, jpegs).cpu().numpy())
    values = dict(parent_row=ids[keep], d435_ns=matches[keep],
                  bowl_xyz_m=np.asarray([locations[t] for t in d435_used]).reshape(-1, 3)[d_inverse].reshape(-1, 2, 3),
                  image=np.asarray(rgb_features, np.float32).reshape(-1, 512)[w_inverse].reshape(-1, 2, 512),
                  baseline_d435_image=np.asarray(baseline_features, np.float32).reshape(-1, 512)[d_inverse].reshape(-1, 2, 512))
    report = dict(parent_windows=len(ids), kept_windows=int(keep.sum()), unsynchronized=int((~timely).sum()),
                  undetected_windows=int((timely & ~keep).sum()), frames=len(captures),
                  detected_frames=len(locations), frame_rejections=dict(rejected))
    return values, report


def prepare(side, detector, camera, mount, profile, visual, config):
    name = side + '-cup'
    source = PARENT / name / 'dataset'
    dest = WORK / name / 'dataset'
    dest.mkdir(parents=True, exist_ok=True)
    meta = read(source/'manifest.json')
    if (digest(source/'windows.npz') != meta['windows_sha256'] or digest(ENCODER/'policy.pt') != meta['encoder_sha256']
            or digest(REFERENCE/'visual_servo_dp/camera.json') != meta['camera_sha256']):
        raise ValueError(f'{side} parent dataset or encoder calibration differs')
    with np.load(source/'windows.npz') as archive:
        data = {k: archive[k] for k in archive.files if k not in ('blank', 'd435_ns', 'd435_image')}
    original = {r['source_key']: r for rows in meta['original'].values() for r in rows}
    episode_records, chunks = {}, []
    for split, episodes in meta['split'].items():
        group = data['split'] == split
        if sorted(set(data['episodes'][group])) != episodes or group.sum() != meta['rows'][split]:
            raise ValueError(f'Inconsistent parent split for {name}/{split}')
    if len(set(data['keys'])) != len(data['keys']):
        raise ValueError(f'Duplicate {name} window')
    wrist_config = read(REFERENCE/'visual_servo_dp/camera.json')['cameras']['wrist_' + side]
    for key in np.unique(data['source_key']):
        ids = np.flatnonzero(data['source_key'] == key)
        episode, = np.unique(data['episodes'][ids])
        split, = np.unique(data['split'][ids])
        session_name, index = key.split('/')[-2:]
        manifest_path = RECORDINGS / session_name / 'manifest.json'
        session = read(manifest_path)
        part, = [s for s in session['segments'] if s['episode_index'] == int(index)]
        bag_path = manifest_path.parent / part['name']
        bag_file, = bag_path.glob('*.mcap')
        if (not session['clean_shutdown'] or session['drops'] or session['drop_ranges']
                or session['cameras']['d435']['calibration']['recorded_depth_alignment'] != 'color'
                or session['runtime_config']['foxglove']['robot_visualization']['cameras']['d435']['down_deg']
                   != read(REFERENCE/'d435_mount.json')['camera']['downDeg']
                or session['cameras']['wrist_' + side]['serial'] != wrist_config['serial']
                or not (digest(bag_file) == part['sha256'] == original[key]['source_mcap_sha256'])):
            raise ValueError(f'Source session, mount or recording checksum differs for {key}')
        values, report = join_episode(bag_path, session, side, data['timestamps_ns'][ids], ids, detector,
                                      camera, mount, profile['planning'], visual, config)
        chunks.append(values)
        episode_records[key] = dict(report, episode=int(episode), split=str(split), mcap=part['name'],
                                    mcap_sha256=part['sha256'], session_manifest_sha256=digest(manifest_path))
        print(name, key, split, report['kept_windows'], '/', len(ids), flush=True)
    joined = {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    order = np.argsort(joined['parent_row'])
    joined = {k: v[order] for k, v in joined.items()}
    rows = joined['parent_row']
    result = {k: v[rows] for k, v in data.items() if k != 'image'}
    result.update(joined, baseline_wrist_image=data['image'][rows])
    result['blank'] = wrist_rgb_features(visual, config, 'wrist_'+side, [np.zeros((224, 392, 3), np.uint8)])[0]
    dt = result['timestamps_ns'] - result['d435_ns']
    wrist_gap = np.diff(result['timestamps_ns'], axis=1)
    offsets = bowl_in_latest_palm(result['palms'][:, -1], result['bowl_xyz_m'])
    if (not np.isfinite(offsets).all() or not np.isfinite(result['image']).all() or not result['valid'][:, 0].all()
            or not ((dt >= 0) & (dt <= MAX_AGE_NS)).all() or not ((wrist_gap >= 75e6) & (wrist_gap <= 125e6)).all()):
        raise ValueError('Invalid joined observation history or teacher')
    splits = {s: sorted(set(result['episodes'][result['split'] == s].tolist())) for s in meta['split']}
    counts = {s: int((result['split'] == s).sum()) for s in splits}
    if not all(counts.values()) or sum(map(len, splits.values())) != len(set().union(*splits.values())):
        raise ValueError('An episode leaked across splits or a split is empty')
    contract = dict(inputs=['rectified_grasp_wrist_rgb', BOWL_IN_PALM], grasp_side=side,
                    palm_link=meta['anchor_dp_io']['palm_link'], history='two wrist times, oldest first, 75–125 ms',
                    relative_xyz='(p_bowl_root[t] - p_latest_palm_root) @ R_root_from_latest_palm (row vector, metres)',
                    position_shape=[2, 3], wrist_features_shape=[2, 512], wrist_preprocessing='calibrated rectification, RGB, 512x512, frozen UMI wrist branch',
                    frame=profile['ee_frame'], color_topic=COLOR, depth_topic=DEPTH, max_past_age_ns=MAX_AGE_NS,
                    clock='MCAP log time, host reception CLOCK_REALTIME; identical D435 RGB/depth headers',
                    detector='SAM3 round open bowl; localize_cup on aligned depth', mount=mount.tolist(),
                    action_frame='latest measured grasp palm', action_order=meta['anchor_dp_io']['action_order'],
                    output_shape=[20, 6], future_ms=list(range(100, 2001, 100)))
    with (dest/'windows.tmp').open('wb') as handle:
        np.savez_compressed(handle, **result)
    (dest/'windows.tmp').replace(dest/'windows.npz')
    write(dest/'manifest.json', dict(schema='kata-cup-wrist-rgb-d435-xyz-v1', profile=meta['profile'],
          split=splits, rows=counts, parent_rows=meta['rows'], parent_split=meta['split'], parent=str(source),
          parent_manifest_sha256=digest(source/'manifest.json'), parent_windows_sha256=meta['windows_sha256'],
          windows_sha256=digest(dest/'windows.npz'), observation=contract, original=episode_records,
          d435_age_ms_p50_p95_max=(np.percentile(dt, [50, 95, 100])/1e6).tolist(), sam3_sha256=SAM3_SHA256,
          encoder_sha256=meta['encoder_sha256'], wrist_calibration_sha256=meta['camera_sha256'],
          training_joint_bracket_ms=meta['max_training_joint_bracket_ms'], preparation_sha256=digest(Path(__file__)),
          perception_sources={str(f): digest(f) for f in [SOURCE/'kata/d435_sam3.py', SOURCE/'compat/replay/pick_place_vision.py',
                             REFERENCE/'visual_servo_dp/geometry.py', REFERENCE/'d435_mount.json']},
          supervision=meta['supervision']))
    print(name, counts, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if list(WORK.glob('*-cup/dataset/manifest.json')) or list(WORK.glob('*-cup/*/path.pt')):
        raise FileExistsError('Prepare into a fresh experiment directory')
    bundle = REFERENCE/'d435-sam3'
    if digest(bundle/'sam3.pt') != SAM3_SHA256:
        raise ValueError('Unexpected SAM3 weights')
    profile = read(SOURCE/'library/profiles/sadocupyakan-v2.json')
    detector = Sam3CupMask(bundle)
    visual, config = load_umi_encoder(ENCODER, 'cuda')
    mount = camera_mount(profile, REFERENCE)
    for side in ('right', 'left'):
        prepare(side, detector, Camera(), mount, profile, visual, config)
