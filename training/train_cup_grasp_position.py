"""Train the grasping wrist DP to predict the measured preclosure palm position."""
from pathlib import Path
import os
import sys

import numpy as np

from kata.modules import read, write
from policies.common.training_contract import sha256
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM, KETTLE_IN_PALM, FINAL_GRASP_XYZ

WORK = Path('/work')
SOURCE = Path('/source')
SPLITS = ('train', 'dev', 'test')


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError(f'Unexpected data or weights: {path}')
    return path


def prepare(side='right'):
    from rosbags.rosbag2 import Reader
    from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
    from kata.detection import NoTarget
    from kata.operator_observation import camera_mount
    from policies.reference_replay.pick_place_vision import localize_depth_cup
    dest = WORK / 'dataset'
    dest.mkdir(exist_ok=True)
    if (dest/'manifest.json').exists() or (WORK/'goal.pt').exists():
        raise FileExistsError('Prepare the goal dataset in a new run directory')
    parent = Path('/mask-run') / f'{side}-cup/dataset'
    meta = read(parent/'manifest.json')
    if meta['schema'] != 'kata-cup-wrist-mask-d435-xyz-v1' or meta['observation']['wrist_camera'] != f'wrist_{side}':
        raise ValueError(f'Expected calibrated {side} wrist cup masks')
    catalog = read(checked(Path('/cup-data') / f'{side}_hand/manifest.json', meta['wrist_landmark_manifest_sha256']))
    by_source = {r['source_key']:r for group in catalog['splits'].values() for r in group}
    geometry_path = SOURCE/'library/cup-grasp-d435.json'
    geometry = read(geometry_path)
    checked(Path('/reference/d435_mount.json'), geometry['mount_sha256'])
    mount = camera_mount(geometry, Path('/reference'))
    codec = Ros2CdrCodec()
    with np.load(checked(parent/'windows.npz', meta['windows_sha256'])) as archive:
        data = {k:archive[k] for k in ('keys','source_key','episodes','timestamps_ns','split','palms','image','tick')}
    fixed_xyz = np.zeros((len(data['keys']), 3))
    goals = np.zeros_like(fixed_xyz)
    keep = np.zeros(len(goals), dtype=bool)
    observations = {}
    for key in np.unique(data['source_key']):
        ids = np.flatnonzero(data['source_key'] == key)
        row, original = by_source[key], meta['original'][key]
        session_file = Path('/recordings')/Path(row['source_session']).name/'manifest.json'
        session = read(checked(session_file, original['session_manifest_sha256']))
        segment, = [s for s in session['segments'] if s['name'] == row['source_segment']]
        folder = session_file.parent / segment['name']
        bag_file, = folder.glob('*.mcap')
        if segment['sha256'] != original['mcap_sha256'] or segment['sha256'] != row['source_mcap_sha256']:
            raise ValueError(f'Recording identity differs for {key}')
        checked(bag_file, segment['sha256'])
        cal = session['cameras']['d435']['calibration']
        with Reader(folder) as bag:
            conn, = [c for c in bag.connections if c.topic == '/camera/center/depth/image_raw']
            # CupMove starts with the bowl on the right. For the left grasp use
            # the first depth exposure at its own annotated approach, after transfer.
            begin = row['start_timestamp_ns'] if side == 'left' else None
            _, stamp, raw = next(bag.messages([conn], start=begin))
            if begin is not None and stamp-begin > 400_000_000:
                raise ValueError(f'Missing fresh handover depth for {key}')
            msg = codec.typestore.deserialize_cdr(raw, conn.msgtype)
        if cal['recorded_depth_alignment'] != 'color' or msg.encoding.lower() not in ('16uc1','mono16') or msg.is_bigendian:
            raise ValueError(f'Invalid aligned Z16 for {key}')
        frame = dict(height=msg.height, width=msg.width, depth_stride=msg.step, depth_z16=msg.data,
                     calibration=cal, depth_scale=cal['depth_scale'])
        commit = row['grasp_anchor_timestamp_ns']
        if (np.any(data['timestamps_ns'][ids, -1] >= commit)
                or set(data['episodes'][ids]) != {row['episode_index']}):
            raise ValueError(f'Wrist window crosses its labeled grasp: {key}')
        receipt = observations[str(key)] = dict(session=session_file.parent.name, episode=row['source_recording_episode_index'],
                    episode_id=row['episode_index'], split=original['split'], mcap_sha256=segment['sha256'], depth_ns=stamp, grasp_ns=commit)
        try:
            poses, _ = localize_depth_cup(frame, mount, geometry['planning'], handover=side=='left')
        except NoTarget as exc:
            receipt['rejection'] = str(exc)
            continue
        ids = ids[data['timestamps_ns'][ids, 0] > stamp]
        fixed_xyz[ids] = receipt['bowl_xyz_m'] = poses['handover_cup' if side=='left' else 'right_cup'][:3, 3].tolist()
        goals[ids] = receipt['grasp_xyz_m'] = row['grasp_anchor_xyz_m']
        keep[ids] = True
    data = {k:v[keep] for k,v in data.items()}
    splits = {s:sorted(set(data['episodes'][data['split'] == s].tolist())) for s in SPLITS}
    counts = {s:int(np.count_nonzero(data['split'] == s)) for s in SPLITS}
    if (not all(counts.values()) or sum(map(len,splits.values())) != len(set().union(*splits.values()))
            or any(set(splits[s]) - set(meta['split'][s]) for s in SPLITS)):
        raise ValueError(f'Missing split or overlapping source episodes: {splits}')
    palms = data['palms'][:, -1]
    target = np.einsum('ni,nij->nj',goals[keep]-palms[:, :3, 3],palms[:, :3, :3])
    data.update(target=target.astype(np.float32), goal_root_m=goals[keep], fixed_bowl_root_m=fixed_xyz[keep])
    np.savez_compressed(dest/'windows.npz', **data)
    write(dest/'manifest.json', dict(schema=f'kata-{side}-cup-final-xyz-v1', target=f'{side}-cup', action_target=FINAL_GRASP_XYZ,
          observation_pose=BOWL_IN_PALM, units='m', split=splits, rows=counts, parent_split=meta['split'],
          parent_path=os.environ['MASK_RUN_HOST'], parent_sha256=sha256(parent/'manifest.json'),
          catalog_sha256=meta['wrist_landmark_manifest_sha256'], encoder_sha256=meta['encoder_sha256'],
          mask_sha256=meta['wrist_mask_sha256'], geometry_sha256=sha256(geometry_path),
          detector_sha256=sha256(SOURCE/'compat/replay/pick_place_vision.py'), episodes=observations,
          windows_sha256=sha256(dest/'windows.npz'), preparer_sha256=sha256(Path(__file__))))
    print('Windows',counts,'episodes',splits,flush=True)


def optimize_epoch(model, optimizer, order, batch_size, image, state, clean):
    import torch
    from torch.nn import functional as F
    model.train()
    for batch in order.split(batch_size):
        step = torch.randint(len(model.alpha), (len(batch),), device=image.device)
        alpha = model.alpha[step, None, None]
        noisy = alpha.sqrt()*clean[batch] + (1-alpha).sqrt()*torch.randn_like(clean[batch])
        prediction = model.denoise(noisy, step, model.condition(image[batch], state[batch]))
        loss = F.smooth_l1_loss(prediction, clean[batch], beta=.3)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.)
        optimizer.step()


def train():
    import torch
    from evaluate_wrist_paths import describe
    from policies.wrist_dp.yakancatch_left_path import LeftPathDP, load_path
    torch.set_num_threads(2)
    manifest = WORK/'dataset/manifest.json'
    meta = read(manifest)
    if meta['action_target'] != FINAL_GRASP_XYZ:
        raise ValueError('Wrong goal labels')
    kettle = meta['observation_pose'] == KETTLE_IN_PALM
    pickup = meta.get('schema') == 'kata-pickup-approach-v1'
    utensil = meta.get('target') if meta.get('schema') == 'kata-utensil-final-xyz-v1' else None
    object_goal = kettle or utensil is not None or pickup
    left_cup = meta.get('target') == 'left-cup'
    if pickup:
        spec = read(SOURCE/'library/profiles/sadocomplete.json')['grasps'][meta['target']]
        standard = dict(spec, **spec.get('live_checkpoint', {}))
        baseline_path = checked(Path('/sadocomplete')/standard['checkpoint_file'], standard['checkpoint_sha256'])
    elif object_goal:
        standard = read(SOURCE/'library/profiles/sadocomplete.json')['grasps']['right-cup']['live_checkpoint']
        baseline_path = checked(Path('/sadocomplete')/standard['checkpoint_file'],standard['checkpoint_sha256'])
    elif left_cup:
        baseline_path = checked(Path('/sadocomplete/left-cup-mask-xyz-20261209-path.pt'),
                                '4f8004d06c4a5adda9ce49800ad4f1294ce3d29488a69cb9c43c5f560afceac0')
    else:
        baseline_path = checked(Path('/sadocomplete/right-cup-mask-xyz-20261209-path.pt'),
                                'fc767e5498f6ce66861adf7b8e687414e1d490788b29ddaf0a18e30f7708')
    base = torch.load(baseline_path, map_location='cpu', weights_only=True)['config']
    cfg = {k:base[k] for k in ('grasp_side','epochs','batch_size','learning_rate','seed','unet_dims',
                               'diffusion_steps','ddim_ticks','sample_seeds','wrist_encoding','observation_pose')}
    cfg.update(profile='cup_pick_left_final_xyz_v1' if left_cup else 'cup_pick_right_final_xyz_v1',
               horizon=1, action_target=FINAL_GRASP_XYZ)
    tea = bool(meta.get('tea_takes'))
    if tea:
        cfg.update(epochs=64, learning_rate=.0003, tea_fraction=.5)
    if pickup:
        cfg.update(profile=base['profile'], pickup_skill=meta['skill'], epochs=64, learning_rate=.0003,
                   observation_pose=meta['observation_pose'],
                   reference_grasp_offset_root_m=(np.array(meta['reference_grasp_m']) - meta['reference_center_m']).tolist())
    elif kettle:
        cfg.update(epochs=64, learning_rate=.0003)
        if 'kinematics' in meta:
            from kata.grasp_geometry import bowl_kinematics
            if meta['kinematics'] != bowl_kinematics():
                raise ValueError('Kettle dataset and trainer use different palm kinematics')
            cfg['ee_kinematics'] = meta['kinematics']
        cfg.update(profile='yakancatch_left_final_xyz_v1', grasp_side='left', wrist_encoding='rectified_binary_kettle_mask',
                   observation_pose=KETTLE_IN_PALM)
        if 'yakancatch_takes' in meta:
            cfg['reference_grasp_offset_root_m'] = (np.array(meta['reference_grasp_m']) - meta['reference_center_m']).tolist()
    elif utensil:
        cfg.update(profile=f'{utensil}_right_final_xyz_v1', grasp_side='right', wrist_encoding=f'rectified_binary_{utensil}_mask',
                   observation_pose=meta['observation_pose'],
                   reference_grasp_offset_root_m=(np.array(meta['reference_grasp_m'])-meta['reference_center_m']).tolist())
    elif tea:
        cfg['initial_sha256'] = meta['initial_sha256']
    out = WORK/'goal.pt'
    if out.exists():
        raise FileExistsError(f'Checkpoint already exists: {out}')
    with np.load(checked(WORK/'dataset/windows.npz', meta['windows_sha256'])) as archive:
        data = dict(archive)
    ids = {s:np.flatnonzero(data['split'] == s) for s in SPLITS}
    for s, indices in ids.items():
        if len(indices) != meta['rows'][s] or sorted(set(data['episodes'][indices])) != meta['split'][s]:
            raise ValueError('Episode split differs from manifest')
    centers = data['fixed_object_root_m' if object_goal else 'fixed_bowl_root_m']
    centers_pair = np.repeat(centers[:,None], 2, axis=1)
    torch.manual_seed(cfg['seed'])
    model = LeftPathDP(cfg).cuda()
    if 'initial_sha256' in cfg:
        pretrained = torch.load(checked(WORK/'initial.pt',cfg['initial_sha256']),map_location='cpu',weights_only=True)
        model.load_state_dict(pretrained['weights'],strict=True)
    image = torch.as_tensor(data['image'], device='cuda')
    state = torch.as_tensor(model.state_features(data['palms'], centers_pair), device='cuda')
    target = torch.as_tensor(data['target'][:,None,:], device='cuda')
    residual = target - state[:,-1:]
    grasp_offsets = None
    if model.reference_grasp_offset is not None:
        grasp_offsets = torch.from_numpy(model.grasp_offset_in_palm(data['palms'])).cuda()
        residual = residual - grasp_offsets
    train_ids = torch.as_tensor(ids['train'], device='cuda')
    if 'initial_sha256' not in cfg:
        for name, value, floor in [('image',image,.015), ('state',state,.01), ('action',residual,.006)]:
            x = value[train_ids].flatten(0,1)
            getattr(model,name+'_mean').copy_(x.mean(0))
            getattr(model,name+'_scale').copy_(x.std(0).clamp_min(floor))
    if tea:
        tea_ids = [int(e) for e in meta['tea_takes']]
        is_tea = np.isin(data['episodes'],tea_ids)
        tea_train = torch.as_tensor(ids['train'][is_tea[ids['train']]],device='cuda')
        other_train = torch.as_tensor(ids['train'][~is_tea[ids['train']]],device='cuda')
    clean = (residual-model.action_mean)/model.action_scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['epochs'])
    history = []
    best = float('inf')
    dev = ids['dev']
    write(WORK/'config.json',cfg)
    for epoch in range(1,cfg['epochs']+1):
        epoch_ids = train_ids
        if tea and len(other_train):
            repeats = tea_train[torch.randint(len(tea_train),(len(other_train),),device='cuda')]
            epoch_ids = torch.cat([other_train,repeats])
        order = epoch_ids[torch.randperm(len(epoch_ids),device='cuda')]
        optimize_epoch(model, optimizer, order, cfg['batch_size'], image, state, clean)
        schedule.step()
        if epoch % 4 and epoch != cfg['epochs']:
            continue
        if not len(dev):
            # The whisk has two independent demonstrations. Reserve the entire second
            # episode for final evaluation and train the prespecified number of epochs.
            if utensil != 'chasen':
                raise ValueError('Missing development episodes')
            if epoch == cfg['epochs']:
                torch.save(dict(profile=cfg['profile'],config=cfg,weights=model.state_dict(),epoch=epoch),WORK/'selected.tmp')
            continue
        model.eval()
        dev_offset = None if grasp_offsets is None else grasp_offsets[dev]
        err = torch.linalg.vector_norm(model.sample(image[dev],state[dev],grasp_offset=dev_offset)-target[dev],dim=-1).cpu().numpy()
        per_ep = {e:float(1000*np.sqrt(np.mean(err[data['episodes'][dev]==e]**2))) for e in meta['split']['dev']}
        score = float(np.mean(list(per_ep.values())))
        if tea and not object_goal and any(e in tea_ids for e in per_ep) and any(e not in tea_ids for e in per_ep):
            score = .5*(np.mean([v for e,v in per_ep.items() if e in tea_ids])
                        + np.mean([v for e,v in per_ep.items() if e not in tea_ids]))
        history.append(dict(epoch=epoch,dev_episode_rmse_mm=score))
        if score < best:
            best = score
            torch.save(dict(profile=cfg['profile'],config=cfg,weights=model.state_dict(),epoch=epoch),WORK/'selected.tmp')
    (WORK/'selected.tmp').replace(out)
    model = load_path(out)
    training_replay = meta.get('evaluation_kind')=='training_replay'
    test = ids['train'] if training_replay else ids['test']
    latest = data['palms'][test,-1]
    truth = data['target'][test]
    near = np.linalg.norm(truth,axis=1) <= .05
    if not near.any():
        raise ValueError('No test windows in the runtime entry region')
    test_ep = data['episodes'][test]
    adjacent = ((test_ep[1:] == test_ep[:-1]) & (np.diff(data['tick'][test])==1))
    stamps = np.diff(data['timestamps_ns'][test,-1])
    adjacent &= (stamps>=75e6) & (stamps<=125e6)
    reports = {}
    predictions = {}
    comparisons = [('final_xyz',model)]
    if object_goal:
        root = centers[test] + np.asarray(meta['reference_grasp_m']) - np.asarray(meta['reference_center_m'])
        reference_local = np.einsum('ni,nij->nj',root-latest[:,:3,3],latest[:,:3,:3])
        comparisons.append(('depth_shifted_teaching',None))
        if pickup:
            comparisons.append(('prior_final_xyz', load_path(baseline_path)))
        if 'baseline_checkpoint_sha256' in meta:
            comparisons.append(('prior_final_xyz', load_path(checked(WORK/'baseline.pt', meta['baseline_checkpoint_sha256']))))
    else:
        comparisons.append(('prior_path_last',load_path(baseline_path)))
    for label, policy in comparisons:
        seeds = cfg['sample_seeds']
        draws = []
        by_seed = {}
        offset = None
        if policy is not None and policy.reference_grasp_offset is not None:
            offset = torch.from_numpy(policy.grasp_offset_in_palm(data['palms'][test])).cuda()
        for seed in seeds:
            draw = reference_local if policy is None else policy.sample(image[test],state[test],seed=seed,grasp_offset=offset)[:,-1,:3].cpu().numpy()
            err = 1000*np.linalg.norm(draw-truth,axis=1)
            root = np.einsum('nij,nj->ni',latest[:,:3,:3],draw) + latest[:,:3,3]
            jitter = 1000*np.linalg.norm(np.diff(root,axis=0)[adjacent],axis=1)
            by_seed[str(seed)] = dict(error_mm=describe(err),near_mm=describe(err[near]),over_10mm=float(np.mean(err>10)),
                                     per_episode_mm={str(e):describe(err[test_ep==e]) for e in np.unique(test_ep)},
                                     consecutive_goal_change_mm=describe(jitter) if jitter.size else None)
            if tea and is_tea[test].any():
                by_seed[str(seed)]['tea_mm'] = describe(err[is_tea[test]])
                if (is_tea[test] & near).any():
                    by_seed[str(seed)]['tea_near_mm'] = describe(err[is_tea[test] & near])
            draws.append(draw)
        draws = np.stack(draws)
        spread = [1000*np.linalg.norm(draws[i]-draws[j],axis=1) for j in range(len(seeds)) for i in range(j)]
        reports[label] = dict(by_seed=by_seed,seed_difference_mm=describe(np.concatenate(spread)))
        predictions[label] = draws
    replay_file = 'fit-replay.npz' if training_replay else 'heldout.npz'
    np.savez_compressed(WORK/replay_file,**predictions,keys=data['keys'][test],truth=truth,palms=latest)
    chosen = torch.load(out,map_location='cpu',weights_only=True)
    np.savez(WORK/'normalization.npz',**{k:v.numpy() for k,v in chosen['weights'].items() if k.endswith(('_scale','_mean'))})
    write(WORK/'training.json',dict(checkpoint_sha256=sha256(out),epoch=chosen['epoch'],config=cfg,history=history,
          criterion=('prespecified final epoch, all demonstrated episodes' if training_replay else
                     'prespecified final epoch, independent test episode' if not len(dev) else
                     'mean development episode endpoint RMSE' if object_goal else 'development episode endpoint RMSE, equal weight to tea and cup families during fine-tuning'),
          dataset_sha256=sha256(manifest), normalization_sha256=sha256(WORK/'normalization.npz'),
          normalization_split='initial training episodes' if 'initial_sha256' in cfg else 'train',
          split=meta['split'],rows=meta['rows'],baseline_sha256=(meta.get('baseline_checkpoint_sha256') if object_goal and not pickup else sha256(baseline_path)),evaluation=reports,
          **({'fit_replay_sha256':sha256(WORK/replay_file)} if training_replay else {'heldout_sha256':sha256(WORK/replay_file)}),
          evaluation_kind='training_replay' if training_replay else 'heldout_episodes',threshold_gate='not_assessed',gpu=torch.cuda.get_device_name(),
          torch=str(torch.__version__),cuda=torch.version.cuda,git_revision=os.environ['SOURCE_GIT'],
          dirty=os.environ['SOURCE_DIRTY'],image_id=os.environ['IMAGE_ID'],
          code_sha256={str(p):sha256(p) for p in (Path(__file__),SOURCE/'vendor/policies/wrist_dp/yakancatch_left_path.py')}))
    print('Selected epoch',chosen['epoch'],'fit replay' if training_replay else 'test',reports['final_xyz']['by_seed'][str(cfg['sample_seeds'][0])],flush=True)


if __name__ == '__main__':
    if sys.argv[1:] in (['prepare'], ['prepare','left']):
        prepare('left' if sys.argv[-1]=='left' else 'right')
    elif sys.argv[1:] == ['train']:
        train()
    else:
        raise SystemExit('Expected prepare or train')
