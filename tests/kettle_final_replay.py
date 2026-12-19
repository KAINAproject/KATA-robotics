"""Replay held-out wrist images through the live mask, DP graph and object receipt."""
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from kata import taught
from kata.grasp_observation import GraspMasks
from kata.grasp_geometry import DEPTH_LANDMARKS, grasp_window
from kata.modules import read, write
from kata.recorded_grasps import wrist_images
from kata.trajectory.grasp_path import GraspPolicies, final_position_goal, measured_grasp_pose, solve_grasp_goal
from policies.reference_replay.pinocchio_ik import IKError, TablePinocchioIK
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder


def replay(run, *, candidate=False, profile=Path('/kata/library/profiles/sadocomplete.json'), tea_fit=False):
    config = taught.grasp_profile(read(profile), 'live')
    training = read(run/'training.json')
    meta = read(taught.checked(run/'dataset/manifest.json',training['dataset_sha256']))
    name = meta.get('target', 'kettle')
    spec = config['grasps'][name]
    side = spec['side']
    hand = ('right','left').index(side)
    cup = name == 'left-cup'
    if candidate:
        spec['checkpoint_sha256'] = training['checkpoint_sha256']
    else:
        assert spec['checkpoint_sha256'] == training['checkpoint_sha256']
    training_replay = tea_fit or meta.get('evaluation_kind')=='training_replay'
    split = 'train' if training_replay else 'test'
    with np.load(taught.checked(run/'dataset/windows.npz',meta['windows_sha256'])) as windows:
        keep = windows['split']==split
        if tea_fit:
            assert cup and all(t['split']=='train' for t in meta['tea_takes'].values())
            keep &= np.isin(windows['episodes'],[int(eid) for eid in meta['tea_takes']])
            fit_features = windows['image'][keep]
            fit_centers = np.repeat(windows['fixed_bowl_root_m'][keep,None],2,axis=1)
        stamps, palms, truth, keys, ids = [windows[k][keep] for k in ('timestamps_ns','palms','target','keys','episodes')]
    if not tea_fit:
        replay_file, checksum = (('fit-replay.npz','fit_replay_sha256') if training_replay else ('heldout.npz','heldout_sha256'))
        with np.load(taught.checked(run/replay_file,training[checksum])) as held:
            np.testing.assert_array_equal(keys,held['keys'])
            expected = held['final_xyz'][0]
    if cup:
        from segmenter import WristMasks
        root = Path('/reference/visual_servo_dp')
        identity = read(root/'refinement.json')
        taught.checked(root/'cup_hand/weights/best.pt',identity['detector_sha256'])
        taught.checked(root/'camera.json',identity['camera_sha256'])
        masker = GraspMasks(WristMasks(),identity)
    else:
        masker = GraspMasks(None,{})
    masker.prepare(config,name)
    visual, enc_cfg = load_umi_encoder(Path('/encoder'),'cuda')
    policies = GraspPolicies(visual,enc_cfg,config['encoder_sha256'])
    if candidate:
        with patch.object(taught, 'grasp_checkpoint', return_value=run/'goal.pt'):
            captured = policies.prepare(config,name)
    else:
        captured = policies.prepare(config,name)
    if tea_fit:
        states = captured.model.state_features(palms,fit_centers)
        expected = captured.model.sample(torch.from_numpy(fit_features).cuda(),torch.from_numpy(states).cuda())[:,0].cpu().numpy()
    takes = meta.get('takes', {**meta['tea_takes'], **meta.get('yakancatch_takes', {})})
    draws, timings = np.empty_like(truth), []
    for eid in np.unique(ids):
        episode = takes[str(eid)]
        assert episode['split']==split
        indices = np.flatnonzero(ids==eid)
        jpegs = wrist_images(episode, stamps[indices],side=side)
        shot = dict(target=name,landmark='bowl_center' if cup else DEPTH_LANDMARKS[name],source='fixed_depth',frame=config['ee_frame'],side=side,camera='d435',
                    sequence=1,session_id=episode['session'],monotonic_ns=episode['depth_ns'],xyz_m=episode['center_m'])
        for i in indices:
            pair = stamps[i]
            start = perf_counter()
            visible, masks = masker.segment(config,name,[(int(t),jpegs[t],None) for t in pair],str(keys[i]) if cup else str(eid))
            obs = dict(target=name,side=side,mask_sha256=spec['mask_sha256'],stamps=pair.tolist(),
                       masks=masks,target_visible=visible,**{'bowl' if cup else name:shot})
            point = policies.predict(config,name,obs,palms[i])
            assert point.shape==(1,3)
            draws[i] = point[0]
            timings.append(1000*(perf_counter()-start))
    parity = np.linalg.norm(np.asarray(draws)-expected,axis=1)*1000
    error = np.linalg.norm(np.asarray(draws)-truth,axis=1)*1000
    print(f'{len(draws)} {split} raw wrist pairs, maximum runtime/offline difference {max(parity):.3f} mm, '
          f'endpoint median/p95 {np.median(error):.2f}/{np.percentile(error,95):.2f} mm, '
          f'local mask+DP median/p95 {np.median(timings):.1f}/{np.percentile(timings,95):.1f} ms')
    assert max(parity)<2., 'Live inference differs from the selected checkpoint evaluation'
    if name == 'kettle' and meta.get('kinematics'):
        from kata.grasp_observation import recorded_pair
        from kata.tasks import TaskCatalog
        ceremony = taught.grasp_profile(TaskCatalog(profile.parents[1]).profile_config(
            'sadocompletev2.3', 'sadocomplete'), 'live')
        window = grasp_window(ceremony, name, taught.ROOT)
        shot = dict(target=name, landmark='body_center', source='fixed_depth', camera='d435', side=side,
                    frame=ceremony['ee_frame'], session_id=window['measured_reference']['session'], sequence=1,
                    monotonic_ns=window['recorded_depth']['depth_ns'], xyz_m=window['reference_object_xyz_m'])
        solver = TablePinocchioIK(np.eye(4), ceremony['ik'])
        samples = []
        for frame in range(window['start_frame'], window['grasp_frame']+1):
            pair = recorded_pair(ceremony, name, frame, 0, window)
            visible, masks = masker.segment(config, name, pair, shot['session_id'])
            poses = np.stack([solver.forward(q)[hand] for _, _, q in pair])
            observation = dict(target=name, side=side, mask_sha256=spec['mask_sha256'],
                               stamps=[t for t, _, _ in pair], masks=masks, target_visible=visible, kettle=shot)
            point = policies.predict(config, name, observation, poses)[0]
            goal = poses[-1, :3, 3] + poses[-1, :3, :3] @ point
            samples.append(dict(frame=frame, visible=bool(visible), goal_xyz_m=goal.tolist(),
                                error_mm=float(1000*np.linalg.norm(goal-window['grasp_xyz_m']))))
        write(run/'runtime-replay.json', dict(heldout_windows=len(draws), runtime_parity_max_mm=float(max(parity)),
              heldout_error_p50_mm=float(np.median(error)), heldout_error_p95_mm=float(np.percentile(error,95)),
              ceremony='sadocompletev2.3', reference_grasp_m=window['grasp_xyz_m'], samples=samples))
    if cup or name in ('chakin','chasen'):
        window = grasp_window(config,name,taught.ROOT)
        hz = spec.get('replan_hz', config['grasp_control']['replan_hz'])
        assert hz==(1 if cup else 2) and spec['horizon']==1 and np.isclose(window['entry_radius_m'],.05 if cup else .1)
        if cup:
            np.testing.assert_allclose(spec['reference_bowl_xyz_m'],meta['reference_center_m'])
        solver = TablePinocchioIK(np.eye(4),config['ik'])
        commands = taught.trajectory(config)['commands']
        entry = commands[window['start_frame']]
        taught_pose = measured_grasp_pose(config,window,solver,hand)
        errors, angles, accepted, rejected = [], [], [], {}
        approach = {}
        from kata.trajectory.taught_replay import retarget_grasp_section
        first, start_frame = window['approach_frame'], window['start_frame']
        nominal = commands[first:start_frame+1]
        arm_poses = np.stack([solver.forward(q) for q in nominal])
        for eid in np.unique(ids):
            take = takes[str(eid)]
            if cup:
                delta = np.asarray(take['center_m']) - spec['reference_bowl_xyz_m']
                approach[eid] = (entry,taught_pose,np.array(window['grasp_xyz_m'])+delta)
                continue
            shot = dict(target=name,landmark=DEPTH_LANDMARKS[name],source='fixed_depth',camera='d435',side=side,
                        frame=config['ee_frame'],run_id='replay',session_id=take['session'],sequence=1,xyz_m=take['center_m'])
            delta = taught.object_offset(config,name,window,shot,'replay')
            alternate = taught.alternate_grasp(window,take['center_m'])
            rot = Rotation.from_quat(alternate['rotation_from_reference_xyzw']) if alternate else None
            goal_pose = taught_pose.copy()
            if rot is not None:
                goal_pose[:3,:3] = rot.as_matrix() @ goal_pose[:3,:3]
            path = retarget_grasp_section(nominal,arm_poses,first,nominal[0],window,delta,config['rejoin_frames'],solver,rot)
            approach[eid] = (path[-1],goal_pose,np.array(window['grasp_xyz_m'])+delta)
        for i,(palm,point) in enumerate(zip(palms[:,-1],draws)):
            seed,orientation,shifted = approach[ids[i]]
            goal = final_position_goal(palm,point[None],orientation)
            try:
                q = solve_grasp_goal(solver,entry,seed,hand,goal,config['cup_pick'] if cup else None)
            except IKError as exc:
                rejected[str(keys[i])] = str(exc)
                continue
            fk = solver.forward(q)[hand]
            errors.append(np.linalg.norm(fk[:3,3]-goal[:3,3]))
            angles.append(np.arccos(np.clip((np.trace(fk[:3,:3].T @ goal[:3,:3])-1)/2,-1,1)))
            accepted.append(np.linalg.norm(fk[:3,3]-shifted) <= spec['tracking_tolerance_m'])
        if errors:
            assert max(errors)<=config['ik']['position_tolerance_m'] and max(angles)<=config['ik']['rotation_tolerance_rad']
        report = dict(target=name,evaluation_kind='training_replay' if training_replay else 'heldout_episodes',
                      windows=len(draws),ik_solved=len(errors),ik_rejections=rejected,within_tracking_radius=int(sum(accepted)),
                      checkpoint_sha256=spec['checkpoint_sha256'],
                      geometry_sha256=meta['geometry_sha256'] if cup else spec['depth_geometry_sha256'],start_frame=window['start_frame'],
                      runtime_offline_max_mm=float(max(parity)),ik_max_mm=1000*max(errors) if errors else None,
                      ik_rotation_max_rad=max(angles) if angles else None,error_p50_mm=float(np.median(error)),error_p95_mm=float(np.percentile(error,95)),
                      mask_dp_p50_ms=float(np.median(timings)),mask_dp_p95_ms=float(np.percentile(timings,95)))
        if cup and not tea_fit and any(t['split']==split for t in meta['tea_takes'].values()):
            tea = np.isin(ids,[int(eid) for eid in meta['tea_takes']])
            solved = np.array([str(k) not in rejected for k in keys])
            report['heldout_tea'] = dict(windows=int(tea.sum()),ik_solved=int((tea&solved).sum()),
                within_tracking_radius=int(np.asarray(accepted,dtype=bool)[tea[solved]].sum()),
                error_p50_mm=float(np.median(error[tea])),error_p95_mm=float(np.percentile(error[tea],95)))
        write(run/('tea-fit-runtime-replay.json' if tea_fit else 'runtime-replay.json'),report)
        print({k:v for k,v in report.items() if k!='ik_rejections'},flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--candidate',action='store_true')
    parser.add_argument('--profile',type=Path,default=Path('/kata/library/profiles/sadocomplete.json'))
    args = parser.parse_args()
    replay(args.run,candidate=args.candidate,profile=args.profile)
    meta = read(args.run/'dataset/manifest.json')
    if meta.get('target')=='left-cup' and all(t['split']=='train' for t in meta['tea_takes'].values()):
        replay(args.run,candidate=args.candidate,profile=args.profile,tea_fit=True)
