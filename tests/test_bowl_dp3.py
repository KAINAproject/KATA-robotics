from pathlib import Path
from unittest import TestCase

import numpy as np

from kata.chasen_dp3 import BOWL_AXES, bowl_crop
from kata.task_plan import configured_teaching, teaching_choices, teaching_plan
from kata.tasks import TaskCatalog, apply_approach_modes


def cup_action():
    return np.r_[np.zeros(3), BOWL_AXES.T[:, 0], BOWL_AXES.T[:, 1]]


def dimensions(height=.068):
    bounds = [[0., 0., 0.], [.11, .11, height]]
    return dict(right_cup=dict(bounds=bounds), handover_cup=dict(bounds=bounds))


class BowlDP3Test(TestCase):
    def test_cup_pose_and_finger_contract(self):
        from kata.trajectory import chasen_live as live, bowl_grip
        from kata.detection import ObservationUnavailable
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        from kata.trajectory.catchreal_fingers import finger_commands
        center = np.array([.3,.04,-.4])
        for side in ('right','left'):
            rule = cfg[side+'_cup_dp3']
            name = side+'-cup'
            pose = np.eye(4)
            pose[:3,3] = center + BOWL_AXES @ [.01,.02,.03]
            np.testing.assert_allclose(live.cup_state(pose, center), [.01,.02,.03])
            point, rot = live.cup_endpoint(dict(action=cup_action(),sha256=rule['sha256']), rule, center)
            np.testing.assert_allclose(point, center)
            np.testing.assert_allclose(rot,np.eye(3),atol=1e-8)
            for bad in (np.zeros((16,21)),np.full(9,np.nan),np.zeros(9)):
                with self.assertRaises(ObservationUnavailable):
                    live.cup_endpoint(dict(action=bad,sha256=rule['sha256']),rule,center)
            for kind, height in enumerate((.068,.052,.041),1):
                src = bowl_grip.recording(rule, dict(quality=dimensions(height)), name)
                self.assertEqual(src['cup_type'],kind)
                grip = finger_commands(src, name)
                self.assertEqual(grip.shape,(src['samples'],12))
                np.testing.assert_allclose(np.rad2deg(grip[0,9:11]), [-15,0], atol=2)
                np.testing.assert_allclose(np.rad2deg(grip[-1,9:11]), [90,70], atol=3)
            for anchor in ({}, dict(quality=dimensions(.15))):
                with self.assertRaises(ObservationUnavailable):
                    bowl_grip.recording(rule,anchor,name)

    def test_missing_thumb_feedback_blocks_either_approach(self):
        from unittest.mock import Mock
        from kata.trajectory import bowl_grip
        settings = dict(command_hz=50, settle_seconds=0, home_tolerance_rad=.15)
        grip = np.zeros((2, 12))
        grip[0, 9] = np.deg2rad(-15)
        for hand, joints in enumerate(([16,17], [35,36])):
            path = np.ones((10,38))
            motion = Mock(last_receipt=dict(sent_ns=42))
            motion.feedback_sample.return_value = (path[0], 43)
            with self.assertRaisesRegex(RuntimeError, '親指.*静止'):
                bowl_grip.open_for_approach(motion, path, hand, grip, 2., settings)
            _, rows, stamps = motion.segment.call_args.args
            np.testing.assert_array_equal(np.delete(rows[0],joints),np.delete(rows[1],joints))
            np.testing.assert_array_equal(rows[1,joints],grip[0,9:11])
            self.assertLessEqual(abs(rows[1]-rows[0]).max()/stamps[1],2.)

    def test_live_plan_and_per_hand_ik_override(self):
        catalog = TaskCatalog(Path('/kata/library'))
        task = catalog.tasks['sadocompletev3.1']
        config = catalog.profile_config(task['id'], 'sadocomplete')
        source = catalog.verified_annotation(task)
        choices = teaching_choices(source, config, catalog.skills)
        actions, ik = configured_teaching(task, source, choices, catalog.skills)
        _, steps = teaching_plan(task, source, choices, actions, ik)
        for number, side in [(1, 'right'), (6, 'left')]:
            name = side + '-cup'
            step, = [s for s in steps if number in s['action_ids'] and 'ik_grasp' in s['args']]
            self.assertEqual(step['args']['measured_grasp'], name)
            self.assertEqual(step['args']['ik_grasp'], name)
            self.assertTrue({f'predict-{name}-dp3', f'observe-{name}-cloud'} <= set(catalog.skills[step['skill']]['uses']))
            self.assertNotIn(side + '_cup_dp3', catalog.tasks['sadocompletev3'])
        apply_approach_modes(config, dict(task, action_refinement_modes={'6': 'ik'}))
        self.assertNotIn('left_cup_dp3', config)
        self.assertIn('right_cup_dp3', config)

    def test_crop_uses_fixed_training_axes_and_hand_bounds(self):
        center = np.array([.35, -.2, -.4])
        pose = np.eye(4)
        pose[:3, 3] = center
        points = np.array([[0., 0., -.025], [0., 0., -.027], [.05, 0., 0.], [.101, 0., 0.]])
        local, mask = bowl_crop(center + points @ BOWL_AXES.T, center, pose)
        np.testing.assert_allclose(local, points[[0, 2]], atol=1e-10)
        np.testing.assert_array_equal(mask, [False, True])

    def test_measured_approaches_close_and_hold_recorded_fingers(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from kata import taught
        from kata.grasp_geometry import grasp_window
        from kata.skill_dialog import SkillJob
        from kata.trajectory import chasen_live, taught_replay as replay

        catalog = TaskCatalog(Path('/kata/library'))
        task = catalog.tasks['sadocompletev3.1']
        cfg = catalog.profile_config(task['id'], 'sadocomplete')
        source = catalog.verified_annotation(task)
        choices = teaching_choices(source, cfg, catalog.skills)
        actions, ik = configured_teaching(task, source, choices, catalog.skills)
        _, steps = teaching_plan(task, source, choices, actions, ik)
        with TemporaryDirectory() as tmp, patch.object(replay, 'step_dir', return_value=Path(tmp)):
            replay.prepare(dict(mode='live', step=1), cfg)
            data = replay.load(dict(mode='live', inputs={'plan': 1}), cfg)
        for name in ('right-cup', 'left-cup'):
            args, = [s['args'] for s in steps if s['args'].get('ik_grasp') == name]
            first = args['first_frame']
            spec = grasp_window(taught.grasp_profile(cfg, 'live'), name, taught.ROOT)
            shot = dict(quality=dimensions(),target='bowl', landmark='bowl_center', xyz_m=spec['reference_bowl_xyz_m'])
            receipt = dict(frame=first, sent_ns=1, command=data[1][first].tolist())
            job = SkillJob(dict(mode='live', args=args, inputs=dict(last_motion_receipt=receipt)), Mock())
            motion = Mock(last_receipt=receipt)

            from kata.trajectory import bowl_grip
            rule = cfg[name.replace('-', '_')+'_dp3']
            from kata.trajectory.catchreal_fingers import finger_commands
            grip = finger_commands(rule['finger_recordings'][0], name)
            fingers = slice(7,19) if name == 'right-cup' else slice(26,38)

            def reach(job, config, motion, solver, target, bowl, path, stamps, first, knots):
                self.assertEqual(target, name)
                np.testing.assert_array_equal(path[:,fingers][:,9:11], np.tile(grip[0,9:11], (len(path),1)))
                motion.last_receipt = dict(command=path[-1].tolist(), sent_ns=2)
                return solver.forward(path[-1])[int(name == 'left-cup'), :3, 3], np.zeros((1024,3))

            def send(label, rows, clock, **kwargs):
                np.testing.assert_allclose(rows[0], motion.last_receipt['command'])
                motion.last_receipt = dict(command=rows[-1].tolist(), sent_ns=3)

            motion.segment.side_effect = send
            with (patch.object(replay, 'boundary_result', return_value={'outputs': {}}),
                  patch.object(replay, 'observe_bowl', return_value=shot),
                  patch('kata.trajectory.cup_fingers.wait_for_thumb'),
                  patch.object(chasen_live, 'bowl_reach', side_effect=reach) as approach,
                  patch.object(chasen_live, 'bowl_closure', return_value=grip) as closure,
                  patch.object(replay, 'wait_for_grasp', return_value=(None, 2)) as check):
                replay.replay(job, cfg, None, motion=motion, prepared=data)
            approach.assert_called_once()
            check.assert_called_once()
            self.assertEqual(check.call_args.args[3]['tracking_tolerance_m'], .010)
            if name == 'left-cup':
                self.assertTrue(check.call_args.args[3]['stationary_near_goal'])
                self.assertFalse(check.call_args.args[3]['rolling_arrival'])
                limits = closure.call_args.args[1]['left_cup_dp3']
                self.assertEqual(limits['closure_rotation_rad'], rule['closure_rotation_rad'])
                self.assertEqual(limits['closure_tolerance_m'], rule['closure_tolerance_m'])
                self.assertEqual(rule['closure_rotation_rad'], .07)
            # The learned orientation already includes the final wrist angle.
            self.assertEqual(motion.segment.call_count, 5 if name == "right-cup" else 3)
            self.assertNotIn('right_cup_yaw_up', [c.args[0] for c in motion.segment.call_args_list])
            close, carry = motion.segment.call_args_list[-2:]
            rows, times = close.args[1:]
            np.testing.assert_allclose(rows[-1,fingers], grip[-1])
            if name == 'left-cup':
                np.testing.assert_array_equal(rows[1:,fingers][:,9:11], grip[:,9:11])
            else:
                self.assertEqual(motion.segment.call_args_list[-3].args[0], "right_cup_mpf_close")
                self.assertTrue(motion.smooth_right_cup)
            velocities = abs(np.diff(rows,axis=0))/np.diff(times)[:,None]
            mpa = fingers.start + 9
            fast = [mpa,mpa+1] if name == 'right-cup' else [mpa]
            self.assertLessEqual(np.delete(velocities,fast,axis=1).max(), 2.00001)
            if name == 'right-cup':
                self.assertAlmostEqual(velocities[:,mpa+1].max(), 0.)
            self.assertLessEqual(velocities[:,mpa].max(), 5.00001)
            self.assertGreater(velocities[:,mpa].max(), 4.9)
            moving = np.flatnonzero(np.diff(rows[:,mpa]) > .005)
            self.assertLess(times[moving[-1]+1]-times[moving[0]], .45)
            np.testing.assert_array_equal(np.delete(rows, fingers, axis=1),
                                          np.delete(np.tile(rows[0], (len(rows),1)), fingers, axis=1))
            held = carry.args[1][:,fingers]
            np.testing.assert_array_equal(held, np.tile(grip[-1], (len(held),1)))
            first = args['last_frame']
            end = rule['grip_rejoin_frame']
            release = rule['grip_release_frame']
            path = np.zeros(((end-first)*5+1,38))
            bowl_grip.carry(motion, path, first, np.arange(0,len(path),5))
            count = (release-first)*5+1
            np.testing.assert_array_equal(path[:count,fingers], np.tile(grip[-1],(count,1)))
            np.testing.assert_array_equal(path[-1], 0)
            self.assertIsNone(motion.bowl_grip)

    def test_right_mpa_leads_mpf_on_all_recordings(self):
        from unittest.mock import Mock, patch
        from kata.trajectory import bowl_grip, catchreal_fingers
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        for source in cfg['right_cup_dp3']['finger_recordings']:
            grip = catchreal_fingers.finger_commands(source,'right-cup')
            start = np.zeros(38)
            start[7:19] = grip[0]
            motion = Mock(last_receipt=dict(command=start,sent_ns=2))
            args = motion,0,grip,2.,source['duration_s']
            with patch('kata.trajectory.cup_fingers.wait_for_thumb') as wait:
                bowl_grip.close(*args,settings=cfg['execution'])
                self.assertEqual([c.args[2] for c in wait.call_args_list],[[16],[17]])
                half = (start[16]+grip[-1,9])/2
                self.assertAlmostEqual(wait.call_args_list[0].args[3][0],half)
            initial, lead, flex = motion.segment.call_args_list
            _, pre, times = initial.args
            np.testing.assert_allclose(pre[:,17],start[17])
            self.assertAlmostEqual(pre[-1,16],half)
            self.assertLessEqual(np.max(np.diff(pre[:,16])/np.diff(times)),5.00001)
            _, rows, t = lead.args
            np.testing.assert_allclose(pre[-1],rows[0])
            np.testing.assert_allclose(rows[:,16],half)
            self.assertGreater(rows[1,17],start[17])
            self.assertLess(t[-1],.37)
            self.assertAlmostEqual(np.max(np.diff(rows[:,17])/np.diff(t)),4.)
            _, tail, clock = flex.args
            np.testing.assert_array_equal(tail[0],rows[-1])
            np.testing.assert_array_equal(tail[:,17],1.2)
            np.testing.assert_array_equal(tail[-1,17:19],[1.2,1.2])
            self.assertLessEqual(np.max(tail[:,17:19]),1.2)
            self.assertGreater(tail[1,16],tail[0,16])
            for q,times in [(rows,t),(tail,clock)]:
                self.assertTrue(np.all(np.diff(times)>0))
                v = abs(np.diff(q,axis=0))/np.diff(times)[:,None]
                self.assertLessEqual(np.delete(v,[16,17],axis=1).max(),2.00001)
            np.testing.assert_allclose(tail[-1,7:19],grip[-1])
            for count in (1,2):
                motion.segment.reset_mock()
                with patch('kata.trajectory.cup_fingers.wait_for_thumb',
                           side_effect=[None]*(count-1)+[RuntimeError('thumb')]):
                    with self.assertRaisesRegex(RuntimeError,'thumb'):
                        bowl_grip.close(*args,settings=cfg['execution'])
                self.assertEqual(motion.segment.call_count,count)

    def test_joined_cup_transfer_moves_through_lift_and_centers_bowl(self):
        from unittest.mock import Mock, patch
        from kata import taught
        from kata.tasks import join_right_cup_transfer
        from kata.motion_client import RemoteMotion
        from kata.skill_dialog import SkillJob
        from kata.trajectory import cup_wrist
        from kata.trajectory.taught_replay import TablePinocchioIK
        pick = dict(skill="replay-taught-section",profile="sadocomplete",action_ids=[1],
                    args=dict(first_frame=0,last_frame=150,measured_grasp="right-cup",ik_grasp="right-cup"))
        place = dict(pick,action_ids=[2],args=dict(first_frame=150,last_frame=330))
        for step in (pick,place):
            self.assertEqual(join_right_cup_transfer(dict(steps=[step]))["steps"],[step])
        joined, = join_right_cup_transfer(dict(steps=[pick,place]))["steps"]
        self.assertEqual(joined["action_ids"],[1,2])
        self.assertEqual(joined["args"]["last_frame"],330)
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        solver = TablePinocchioIK(np.eye(4),cfg['ik'])
        q = taught.trajectory(cfg)['commands']
        path,t,k = taught.recorded_playback(cfg['recorded_sections'][0],q,0,330)
        before = path.copy()
        p = solver.forward(q[92])[0]
        seat = solver.forward(q[268])[0]
        center = p[:3,3] + p[:3,:3] @ seat[:3,:3].T @ np.array([0.,.11,-.04])
        info = cup_wrist.center_held_bowl(path,k,solver,q[92],center)
        self.assertLess(info['shift_y_m'],0)
        self.assertAlmostEqual(info['planned_center_m'][1],.05,delta=.0003)
        np.testing.assert_allclose(path[k[325]:],before[k[325]:],atol=1e-10)
        m = RemoteMotion(SkillJob({},Mock(return_value=dict(command=path[-1].tolist()))),Mock(failure=None))
        m.stop.is_set.return_value = False
        m.travel_kinematics = solver
        m.smooth_right_cup = True
        m.reference_travel_pacing = cfg['reference_travel_pacing']
        with patch('kata.trajectory.preview.section'):
            m.segment('taught_reference',path[k[92]:],t[k[92]:],first_frame=92,preview_indices=k[92:]-k[92])
        m.job.ask.assert_called_once()
        data = m.job.ask.call_args.kwargs
        xyz = np.stack([solver.forward(row)[0,:3,3] for row in np.array(data['commands'])])
        speeds = np.linalg.norm(np.diff(xyz,axis=0),axis=1)/np.diff(data['times'])
        j = k[150]-k[92]
        self.assertGreater(speeds[j-4:j+5].min(),.01)
        np.testing.assert_allclose(xyz[k[268]-k[92]],solver.forward(path[k[268]])[0,:3,3])

    def test_right_reach_cruises_until_final_braking(self):
        from kata import taught
        from kata.trajectory import cup_wrist, chasen_live
        from kata.trajectory.taught_replay import TablePinocchioIK
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        solver = TablePinocchioIK(np.eye(4),cfg['ik'])
        q = taught.trajectory(cfg)['commands']
        path,t,k = taught.recorded_playback(cfg['recorded_sections'][0],q,0,92)
        cup_wrist.smooth_right_transfer(path,t,k[-1],solver)
        before = path.copy()
        cup_wrist.pace_right_reach(path,t,solver)
        np.testing.assert_array_equal(before,path)
        self.assertTrue(np.all(np.diff(t)>0))
        xyz = np.stack([solver.forward(row)[0,:3,3] for row in path])
        speed = np.linalg.norm(np.diff(xyz,axis=0),axis=1)/np.diff(t)
        self.assertLessEqual(speed.max(),.060001)
        mid = (t[:-1] > t[0]+.35) & (t[1:] < t[-1]-.35)
        np.testing.assert_allclose(speed[mid],.060,atol=.0001)
        rule = cfg['right_cup_dp3']
        speeds = [chasen_live.cup_speed(d,.060,rule,.025,brake_start=.035)
                  for d in (.1,.06,.035,.025,.015)]
        np.testing.assert_allclose(speeds,[.060,.060,.060,.0425,.025])

    def test_right_transfer_endpoints_and_lift(self):
        from kata import taught
        from kata.trajectory import cup_wrist
        from kata.trajectory.taught_replay import TablePinocchioIK
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        solver = TablePinocchioIK(np.eye(4),cfg['ik'])
        q = taught.trajectory(cfg)['commands']
        for first,last in [(0,92),(92,150),(150,330)]:
            path,times,knots = taught.recorded_playback(cfg['recorded_sections'][0],q,first,last)
            end = knots[min(last,268)-first]
            before = path.copy()
            slow_path, slow_clock = path.copy(), times.copy()
            cup_wrist.smooth_right_transfer(path,times,end,solver,lift=first==92)
            if first:
                cup_wrist.smooth_right_transfer(slow_path,slow_clock,end,solver,lift=first==92,rate=.60)
                np.testing.assert_array_equal(slow_path,path)
                np.testing.assert_allclose(np.diff(slow_clock)[:end]*.60,np.diff(times)[:end],atol=1e-12)
                np.testing.assert_allclose(np.diff(slow_clock)[end:],np.diff(times)[end:],atol=1e-12)
            np.testing.assert_array_equal(path[:,7:],before[:,7:])
            np.testing.assert_array_equal(path[0],before[0])
            np.testing.assert_array_equal(path[end:],before[end:])
            xyz = np.stack([solver.forward(row)[0,:3,3] for row in path[:end+1]])
            speed = np.linalg.norm(np.diff(xyz,axis=0),axis=1)/np.diff(times[:end+1])
            self.assertLessEqual(speed.max(),.230001)
            self.assertLess(max(speed[0],speed[-1]),.005)
            if first==92:
                self.assertGreater(xyz[len(xyz)//4,2],xyz[0,2])
                self.assertLess(np.linalg.norm(xyz[len(xyz)//4,:2]-xyz[0,:2]),.005)

    def test_closure_uses_post_settle_cloud_and_checks_checkpoint(self):
        import base64
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from kata.detection import ObservationUnavailable
        from kata.trajectory import chasen_live
        config = json.loads(Path('/kata/library/tasks/sadocompletev3.1.json').read_bytes())
        config['cameras'] = dict(max_age_ms=300)
        shot = dict(monotonic_ns=101, session_id='s',
                    points=base64.b64encode(np.zeros((128,3), '<f4').tobytes()).decode())
        anchor = dict(quality=dimensions(),session_id='s', xyz_m=[0.,0.,0.])
        solver, job = Mock(), Mock()
        solver.forward.return_value = np.stack([np.eye(4)]*2)
        with TemporaryDirectory() as tmp, patch.object(chasen_live,'step_dir',return_value=Path(tmp)), \
                patch.object(chasen_live,'monotonic_ns',return_value=102):
            for sha in (config['right_cup_dp3']['sha256'], 'wrong'):
                job.ask.side_effect = [shot.copy(), dict(history=[], stamp=101, joints=[0.]*38),
                                       dict(sha256=sha, action=cup_action())]
                args = (job, config, Mock(), solver, 'right-cup', anchor, np.zeros((1024,3)), 100)
                if sha == 'wrong':
                    with self.assertRaises(ObservationUnavailable):
                        chasen_live.bowl_closure(*args)
                else:
                    self.assertEqual(chasen_live.bowl_closure(*args).shape, (config['right_cup_dp3']['finger_recordings'][0]['samples'],12))
                    self.assertEqual(job.ask.call_args_list[0].kwargs['after_ns'],100)

    def test_cup_closure_position_boundary_both_hands(self):
        from unittest.mock import Mock, patch
        from tempfile import TemporaryDirectory
        from kata.trajectory import chasen_live as live
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        solver, job = Mock(), Mock()
        solver.forward.return_value = np.stack([np.eye(4)]*2)
        anchor = dict(quality=dimensions(),session_id='s',xyz_m=[0.,0.,0.])
        with TemporaryDirectory() as tmp, patch.object(live,'step_dir',return_value=Path(tmp)), \
                patch.object(live,'monotonic_ns',return_value=102), \
                patch.object(live,'points',return_value=np.zeros((128,3))):
            for side in ('right','left'):
                rule = cfg[side+'_cup_dp3']
                self.assertEqual(live.cup_speed(.015,.10,rule,.025),.025)
                for distance in (.010,.0101):
                    action = cup_action()
                    action[0] = distance
                    job.ask.side_effect = [dict(session_id='s',monotonic_ns=101),
                                           dict(history=[],stamp=101,joints=[0.]*38),
                                           dict(sha256=rule['sha256'],action=action)]
                    args = (job,cfg,Mock(),solver,side+'-cup',anchor,np.zeros((1024,3)),100)
                    self.assertIsNotNone(live.bowl_closure(*args))
                    import json
                    row = json.loads((Path(tmp)/f"{side}-cup-grip.json").read_text())
                    self.assertEqual(row["warning"], distance > .010)

                # The stationary path compares the fresh prediction with the prior goal.
                motion = Mock(last_receipt=dict(command=[0.]*38))
                for distance in (.022, .034):
                    action = cup_action()
                    action[0] = distance
                    job.ask.side_effect = [dict(session_id='s',monotonic_ns=101),
                                           dict(history=[],stamp=101,joints=[0.]*38),
                                           dict(sha256=rule['sha256'],action=action)]
                    args = (job,cfg,motion,solver,side+'-cup',anchor,np.zeros((1024,3)),100)
                    previous = BOWL_AXES @ np.array([.022,0,0])
                    self.assertIsNotNone(live.bowl_closure(*args, previous=previous))
                    row = json.loads((Path(tmp)/f"{side}-cup-grip.json").read_text())
                    self.assertTrue(row["warning"])
                    self.assertAlmostEqual(row["prediction_shift_m"], abs(distance-.022))

    def test_cup_residual_does_not_require_review_but_cloud_must_be_fresh(self):
        from unittest.mock import Mock, patch
        from tempfile import TemporaryDirectory
        from kata.trajectory import chasen_live as live, taught_replay
        from kata.skill_dialog import SkillJob
        from kata.detection import ObservationUnavailable
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        solver, motion = Mock(), Mock()
        solver.forward.return_value = np.stack([np.eye(4)]*2)
        anchor = dict(quality=dimensions(),session_id='s',xyz_m=[0.,0.,0.])
        def ask(skill, **kw):
            if skill == 'read-joints':
                return dict(history=[],stamp=101,joints=[0.]*38)
            if skill.startswith('observe-'):
                return dict(session_id='s',monotonic_ns=101)
            if skill.startswith('predict-'):
                action = cup_action()
                action[0] = .021
                return dict(sha256=cfg[side+'_cup_dp3']['sha256'],action=action)
            self.fail(f"Unexpected review: {skill}")
        job = SkillJob(dict(mode='live'), ask)
        with TemporaryDirectory() as tmp, patch.object(live,'step_dir',return_value=Path(tmp)), \
                patch.object(live,'monotonic_ns',return_value=102) as clock, \
                patch.object(live,'points',return_value=np.zeros((128,3))), \
                patch.object(taught_replay, 'grasp_review_enabled', return_value=True) as enabled, \
                patch.object(taught_replay,'held_after_review',return_value=([],101)) as held:
            for side in ('left','right'):
                args = (job,cfg,motion,solver,side+'-cup',anchor,np.zeros((1024,3)),100)
                with self.assertLogs(level="WARNING"):
                    self.assertIsNotNone(live.bowl_closure(*args))
                enabled.assert_not_called()
                held.assert_not_called()
                clock.return_value = 10**12
                with self.assertRaises(ObservationUnavailable):
                    live.bowl_closure(*args)
                clock.return_value = 102
                motion.segment.assert_not_called()

    def test_grip_survives_motion_receipt_and_recorded_release(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from kata import taught
        from kata.trajectory import artifacts, taught_replay

        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1', 'sadocomplete')
        from kata.grasp_geometry import recorded_section
        recording = taught.trajectory(cfg)
        q = recording['commands']
        for side, first, last, fingers in [('right',150,330,slice(7,19)), ('left',1160,1330,slice(26,38))]:
            rule = cfg[side+'_cup_dp3']
            source = recorded_section(cfg,first,last)
            start = q[first].copy()
            start[fingers] = np.linspace(.2,1.,12)
            motion = Mock()
            motion.bowl_grip = dict(hand=int(side=='left'), pose=start[fingers].tolist(),
                                    release=rule['grip_release_frame'], rejoin=rule['grip_rejoin_frame'])
            motion.last_receipt = dict(sent_ns=10, command=start.tolist())
            with TemporaryDirectory() as tmp, patch.object(artifacts,'step_dir',return_value=Path(tmp)):
                result = artifacts.boundary_result(dict(step=1), motion, first-1, first, 'last_motion')
            next_motion = Mock()
            next_motion.bowl_grip = result['outputs']['last_motion_receipt']['bowl_grip']
            taught_replay.play_recording(next_motion, source, q, recording['time_s'], first,
                                         q[first:last+1], start, cfg['rejoin_frames'])
            call = next_motion.segment.call_args
            path = call.args[1]
            knots = call.kwargs['preview_indices']
            if side == 'right':
                self.assertLessEqual(path[:,17:19].max(),1.2)
            end = knots[rule['grip_release_frame']-first]+1
            np.testing.assert_array_equal(path[:end,fingers], np.tile(start[fingers],(end,1)))
            np.testing.assert_allclose(path[-1], q[last])
            self.assertIsNone(next_motion.bowl_grip)

    def test_left_hand_dropout_during_approach_and_closure(self):
        import base64
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from kata.detection import ObservationUnavailable
        from kata.trajectory import chasen_live as live

        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        rule = cfg['left_cup_dp3']
        anchor = dict(quality=dimensions(),session_id='s', monotonic_ns=100, xyz_m=[0.,0.,0.])
        ref = np.zeros((1024,3))
        solver, motion, job = Mock(), Mock(), Mock()
        solver.forward.return_value = np.stack([np.eye(4)]*2)
        def send(*args, until, **kwargs):
            self.assertEqual([until() for _ in range(3)], [False,False,True])
            return True
        motion.segment.side_effect = send

        def ask(skill, **args):
            if skill == 'predict-left-cup-dp3':
                np.testing.assert_array_equal(args['measured_state'], np.zeros(3))
                return dict(sha256=rule['sha256'], action=cup_action())
            self.assertEqual(skill, 'observe-left-cup-cloud')
            self.assertEqual(args['after_ns'], 100+len(seen))
            n = next(counts)
            seen.append(n)
            return dict(session_id='s', monotonic_ns=100+len(seen),
                        points=base64.b64encode(np.zeros((n,3),'<f4').tobytes()).decode())
        job.ask.side_effect = ask
        with TemporaryDirectory() as tmp, patch.object(live,'step_dir',return_value=Path(tmp)), \
                patch.object(live,'monotonic_ns',return_value=200), patch.object(live,'measured_at',return_value=np.zeros(38)), patch.object(live.preview,'prediction'):
            seen = []
            counts = iter([252,551,796,12,0,0,20] + [20]*9)
            motion.before_cut = (np.zeros(38), .02)
            motion.begin_waypoint.return_value = "segment"
            motion.last_receipt = motion.waypoint_receipt.return_value = dict(command=np.zeros(38))
            solver.solve.return_value = (np.zeros(38), None)
            live.approach(job,cfg,motion,solver,anchor,(np.zeros(3),BOWL_AXES,None,ref),
                          np.zeros((2,38)),np.arange(2),0,np.arange(2),np.zeros(3),.015,
                          name='left-cup',reference=np.stack([np.eye(4)]*2))
            self.assertEqual(motion.begin_waypoint.call_count, 9)
            self.assertEqual(json.loads((Path(tmp)/'left-cup-dp3.json').read_text())[-10]['hand_retry'],3)
            seen = []
            counts = iter([12,0,0,20])
            args = (job,cfg,motion,solver,'left-cup',anchor,ref,100)
            self.assertEqual(live.bowl_closure(*args).shape,(rule['finger_recordings'][0]['samples'],12))
            seen = []
            counts = iter([0]*4)
            job.ask.reset_mock()
            with self.assertRaisesRegex(ObservationUnavailable,'3回'):
                live.bowl_closure(*args)
            self.assertEqual(job.ask.call_count,4)
            # With a visible bowl but no hand, use the already settled IK pose.
            seen = []
            counts = iter([128]*4)
            with (patch.object(live, 'bowl_crop', return_value=(np.zeros((128,3)),np.ones(128,bool))),
                  patch.object(live, 'log_recognition') as log):
                self.assertIsNone(live.bowl_closure(*args))
                log.assert_called_once_with(job,'left-cup','dp3','ik_fallback',
                                            '茶碗（左）：手の点群が不足したためIKに切り替えました')
            motion.segment.assert_called_once()

    def test_left_margin_excludes_static_bowl_and_preserves_model_crop(self):
        center = np.zeros(3)
        pose = np.eye(4)
        pose[2,3] = -.055
        # Static rim and moving fingers both fall beyond the old 79 mm limit.
        rim = np.array([[.04, y, .035] for y in np.linspace(-.02,.02,32)])
        fingers = np.array([[-.04, y, .035] for y in np.linspace(-.02,.02,32)])
        points = np.vstack((rim, fingers, [-.04,0,.042], [-.11,0,.035]))
        old, mask = bowl_crop(points, center, pose)
        self.assertTrue(mask.all())
        new, mask = bowl_crop(points, center, pose, left_background=rim @ BOWL_AXES)
        np.testing.assert_array_equal(old, new)
        self.assertEqual(len(new),65)
        self.assertTrue(mask[:32].all())
        self.assertFalse(mask[32:64].any())
        self.assertTrue(mask[-1])
        _, static = bowl_crop(points, center, pose, left_background=old)
        self.assertTrue(static.all())

    def test_dropout_resumes_ik_and_logs_once_before_real_grip(self):
        for side in ('right', 'left'):
            with self.subTest(side=side):
                self.check_ik_fallback(side)

    def check_ik_fallback(self, side):
        name = side + '-cup'
        first, last = (0, 150) if side == 'right' else (780, 990)
        arm = slice(0,7) if side == 'right' else slice(19,26)
        fingers = slice(7,19) if side == 'right' else slice(26,38)
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from kata import taught
        from kata.modules import recognition_history
        from kata.grasp_geometry import grasp_window
        from kata.skill_dialog import SkillJob
        from kata.trajectory import chasen_live as live, taught_replay as replay

        catalog = TaskCatalog(Path('/kata/library'))
        cfg = catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        spec = grasp_window(taught.grasp_profile(cfg,'live'),name,taught.ROOT)
        anchor = dict(quality=dimensions(),session_id='s',monotonic_ns=1,target='bowl',landmark='bowl_center',
                      xyz_m=spec['reference_bowl_xyz_m'])
        counts = iter([0,301,293,266,0,0,3,6,0,0])
        def crop(*args, **kwargs):
            n = next(counts)
            return np.zeros((600,3)), np.arange(600) >= n
        def ask(skill, **args):
            self.assertEqual(skill,f'observe-{name}-cloud')
            return dict(session_id='s', monotonic_ns=args['after_ns']+1, points='')
        motion = Mock()
        def segment(label, rows, clock, **kw):
            if label.endswith('_ik_fallback'):
                self.assertFalse(kw['until']())
                self.assertFalse(kw['until']())
            elif 'until' in kw:
                self.assertEqual([kw['until']() for _ in range(3)], [False,False,True])
                motion.last_receipt = dict(command=rows[125].tolist(),sent_ns=2)
                return 1., rows[125]
            np.testing.assert_allclose(rows[0],motion.last_receipt['command'])
            motion.last_receipt = dict(command=rows[-1].tolist(),sent_ns=3)
        motion.segment.side_effect = segment
        with (TemporaryDirectory() as tmp, patch.object(replay,'step_dir',return_value=Path(tmp)),
              patch.object(replay,'observe_bowl',return_value=anchor),
              patch.object(live,'monotonic_ns',side_effect=iter(range(100, 10000, 10))),
              patch.object(live,'measured_at',return_value=np.zeros(38)),
              patch.object(live,'bowl_crop',side_effect=crop),
              patch('kata.trajectory.cup_fingers.wait_for_thumb'),
              patch.object(replay,'wait_for_grasp') as check):
            replay.prepare(dict(mode='live',step=1),cfg)
            data = replay.load(dict(mode='live',inputs={'plan':1}),cfg)
            args = dict(first_frame=first,last_frame=last,measured_grasp=name,ik_grasp=name)
            receipt = dict(frame=first,command=data[1][first].tolist(),sent_ns=1)
            motion.last_receipt = receipt
            job = SkillJob(dict(mode='live',run_id='test',step=4,args=args,inputs=dict(last_motion_receipt=receipt)),ask)
            job.artifact_directory = Path(tmp)
            (Path(tmp)/'step-4').mkdir()
            result = replay.replay(job,cfg,None,motion=motion,prepared=data)
            self.assertEqual([e['event'] for e in recognition_history(Path(tmp))],['ik_fallback'])
            event, = recognition_history(Path(tmp))
            self.assertEqual(event['target'], name)
            self.assertIn('茶碗（左）' if side == 'left' else '茶碗（右）',event['message'])
            check.assert_called_once()
            opening, initial, resumed, *wrist, close, tail = motion.segment.call_args_list
            self.assertEqual(opening.args[0],side+'_cup_thumb_open')
            for part in (initial, resumed):
                np.testing.assert_allclose(np.rad2deg(part.args[1][:,fingers][:,9:11]),
                                           np.tile([-15,0],(len(part.args[1]),1)),atol=2)
            self.assertEqual(close.args[0],side+"_cup_dp3_close")
            self.assertEqual([call.args[0] for call in wrist], ["right_cup_mpa_half", "right_cup_mpf_close"] if side == "right" else [])
            self.assertEqual(resumed.args[0],side+'_cup_ik_fallback')
            rows = resumed.args[1]
            np.testing.assert_allclose(rows[-1,arm], initial.args[1][-1,arm])
            np.testing.assert_array_equal(np.delete(rows,arm,axis=1),np.tile(np.delete(rows[0],arm),(len(rows),1)))
            pose = result['outputs']['last_motion_receipt']['bowl_grip']['pose']
            np.testing.assert_allclose(tail.args[1][-1,fingers],pose)
            self.assertGreater(np.max(np.abs(rows[-1,fingers]-pose)),.1)

    def test_right_arrival_uses_recent_feedback_and_checks_live_pose(self):
        from unittest.mock import Mock, patch
        from kata.trajectory import taught_replay as replay, kettle_return, chasen_live
        from kata.skill_dialog import SkillJob
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        q = np.zeros(38)
        solver = Mock()
        solver.forward.return_value = np.stack([np.eye(4)]*2)
        def ask(skill, **kwargs):
            self.assertEqual(skill,'read-joints')
            return dict(joints=q.tolist(),stamp=300_000_000,
                        history=[(i*20_000_000,q.tolist()) for i in range(4,15)])
        job = SkillJob(dict(mode='live',step=4),ask)
        motion = Mock(last_receipt=dict(sent_ns=290_000_000,command=q.tolist()))
        def reach(*args):
            motion.cup_arrival = (200_000_000,np.eye(3),120)
            return np.zeros(3),np.zeros((1024,3))
        with (patch.object(chasen_live,'bowl_reach',side_effect=reach),
              patch.object(chasen_live,'bowl_closure') as extra,
              patch.object(replay.bowl_grip,'open_for_approach'),
              patch.object(replay.bowl_grip,'close') as close,
              patch.object(replay,'write'), patch.object(replay,'step_dir',return_value=Path('/tmp')),
              patch.object(replay.time,'monotonic_ns',return_value=521_000_000),
              patch.object(kettle_return,'fresh_feedback',return_value=[(q, 300_000_000+i*20_000_000) for i in range(17)])):
            replay.play_bowl_approach(job,cfg,motion,solver,'right-cup',dict(quality=dimensions()),
                                      None,None,0,None,{})
            extra.assert_not_called()
            close.assert_called_once()

    def test_left_cup_stationary_uses_left_pose_and_local_tolerance(self):
        from unittest.mock import Mock, patch
        from kata.trajectory import taught_replay as replay, chasen_live
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        motion, solver = Mock(last_receipt=dict(command=[0.]*38)), Mock()
        poses = np.stack([np.eye(4)]*2)
        poses[:,0,3] = [.30,.012]
        solver.forward.return_value = poses
        def reach(*args):
            motion.cup_stationary = True
            motion.cup_arrival = (200_000_000,np.eye(3),120)
            return np.zeros(3),np.zeros((1024,3))
        with (patch.object(chasen_live,'bowl_reach',side_effect=reach),
              patch.object(chasen_live,'bowl_closure') as extra,
              patch.object(replay.bowl_grip,'open_for_approach'),
              patch.object(replay.bowl_grip,'close') as close,
              patch.object(replay,'write'), patch.object(replay,'step_dir',return_value=Path('/tmp')),
              patch.object(replay.time,'monotonic_ns',return_value=321_000_000),
              patch.object(replay,'wait_for_grasp',return_value=(np.zeros(38),320_000_000)) as check):
            args = dict(mode='live'),cfg,motion,solver,'left-cup',dict(quality=dimensions()),None,None,0,None,{}
            replay.play_bowl_approach(*args)
            self.assertEqual(check.call_args.args[3]['tracking_tolerance_m'],.010)
            extra.assert_not_called()
            self.assertEqual(close.call_args.args[1],1)
            from scipy.spatial.transform import Rotation
            poses[1,0,3] = .00486
            poses[1,:3,:3] = Rotation.from_rotvec([.0813,0,0]).as_matrix()
            replay.play_bowl_approach(*args)
            extra.assert_not_called()
            poses[1,:3,:3] = Rotation.from_rotvec([.101,0,0]).as_matrix()
            replay.play_bowl_approach(*args)
            extra.assert_not_called()
            self.assertEqual(cfg['left_cup_dp3']['closure_rotation_rad'],.07)
            poses[1,:3,:3] = np.eye(3)
            poses[1,0,3] = .016
            with self.assertLogs(level="WARNING"):
                replay.play_bowl_approach(*args)
            self.assertEqual(close.call_count, 4)
            self.assertEqual(cfg['left_cup_dp3']['closure_tolerance_m'],.010)

    def test_settled_tracking_offset_never_requests_a_correction(self):
        from unittest.mock import Mock, patch
        from kata.trajectory import taught_replay as replay, kettle_return
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        spec = dict(tracking_tolerance_m=.015, proportional_tracking=True)
        solver, motion = Mock(), Mock()
        def forward(q):
            poses = np.stack([np.eye(4)]*2)
            poses[0,:3,3] = q[:3]
            return poses
        solver.forward.side_effect = forward
        motion.last_receipt = dict(command=[0.]*38, sent_ns=0)
        for mm in (14, 15, 18, 21, 50):
            q = np.zeros(38)
            q[2] = -mm/1000
            readings = [(q, i*20_000_000) for i in range(1,18)]
            with patch.object(kettle_return, "fresh_feedback", return_value=readings):
                measured, stamp = replay.wait_for_grasp({},motion,cfg,spec,solver,0,np.zeros(3),'right-cup')
            self.assertEqual(stamp, 320_000_000)
            self.assertAlmostEqual(measured[2], -mm/1000)
        motion.segment.assert_not_called()
        solver.solve.assert_not_called()

    def test_right_placement_center_and_original_withdrawal(self):
        from kata import taught
        from kata.trajectory.taught_replay import TablePinocchioIK
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        src, original = cfg['recorded_sections'][:2]
        rule = cfg['right_cup_dp3']
        self.assertEqual((rule['grip_release_frame'],rule['grip_rejoin_frame']), (268,320))
        q = taught.trajectory(cfg)['commands']
        solver = TablePinocchioIK(np.eye(4),cfg['ik'])
        # Recorded bowl center Y was 29 mm. The shoulder midpoint is at 50 mm.
        np.testing.assert_allclose(solver.forward(q[268])[0,:3,3], [.2594,-.03166,-.35421], atol=.0002)
        prev = taught.asset({'reference':original}, 'trajectory.npz')['commands']
        np.testing.assert_allclose(q[320,7:19],prev[1340,7:19])
        rows,clock,knots = taught.recorded_playback(src,q,325,330)
        np.testing.assert_allclose(rows,prev[1490:1641],atol=1e-10)
        self.assertAlmostEqual(clock[-1]-clock[0],3.)

    def test_right_pick_and_placement_use_real_episode_one(self):
        from kata import taught
        from kata.grasp_geometry import recorded_section, grasp_window
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        src = recorded_section(cfg,0,150)
        self.assertIs(src, recorded_section(cfg,150,330))
        self.assertEqual((src['session'],src['episode']), ('CupCatchRealRight',1))
        spec = grasp_window(cfg,'right-cup',taught.ROOT)
        self.assertEqual(spec['measured_reference'],src)
        self.assertEqual(recorded_section(cfg,330,530)['session'],'CupAndYakan12_12')
        q = taught.trajectory(cfg)['commands']
        for first,last in ((0,150),(150,330)):
            rows,clock,knots = taught.recorded_playback(src,q,first,last)
            self.assertTrue(np.all(np.diff(clock)>0))
            np.testing.assert_allclose(rows[knots],q[first:last+1])
        original = recorded_section(cfg,330,530)
        np.testing.assert_allclose(q[330],taught.measured_commands(original,[330])[0])

    def test_right_carry_faster_with_peak_speed_cap(self):
        from unittest.mock import Mock, patch
        from kata import taught
        from kata.motion_client import RemoteMotion
        from kata.skill_dialog import SkillJob
        from kata.trajectory.taught_replay import TablePinocchioIK
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev3.1','sadocomplete')
        solver = TablePinocchioIK(np.eye(4),cfg['ik'])
        commands = taught.trajectory(cfg)['commands']
        for first,last in [(92,150),(150,330)]:
            path,times,knots = taught.recorded_playback(cfg['recorded_sections'][0],commands,first,last)
            motion = RemoteMotion(SkillJob({},Mock(return_value={'command':path[-1].tolist()})),Mock(failure=None))
            motion.stop.is_set.return_value = False
            motion.travel_kinematics = solver
            def clock(pacing):
                motion.reference_travel_pacing = pacing
                with patch('kata.trajectory.preview.section'):
                    motion.segment('taught_reference',path,times,first_frame=first,preview_indices=knots)
                return np.diff(motion.job.ask.call_args.kwargs['times'])
            pacing = cfg['reference_travel_pacing']
            old = clock(dict(pacing,speed_overrides=[]))
            new = clock(pacing)
            lo,hi = knots[max(116-first,0)],knots[min(268,last)-first]
            np.testing.assert_allclose(old[:lo],new[:lo])
            np.testing.assert_allclose(old[hi:],new[hi:])
            self.assertLess(new[lo:hi].sum(),.75*old[lo:hi].sum())
            xyz = np.stack([solver.forward(q)[:,:3,3] for q in path[lo:hi+1]])
            speed = np.linalg.norm(np.diff(xyz,axis=0),axis=2)/new[lo:hi,None]
            self.assertLessEqual(speed.max(),pacing['peak_palm_speed_m_s']+1e-8)
