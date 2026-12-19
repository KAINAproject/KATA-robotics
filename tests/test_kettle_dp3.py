"""Isolated action 03 checks with no camera or robot commands."""
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from kata import taught
from kata.chasen_dp3 import unpack_pair
from kata.grasp_geometry import DEPTH_LANDMARKS, grasp_window
from kata.tasks import TaskCatalog
from kata.task_plan import configured_teaching, teaching_choices, teaching_plan
from kata.skill_dialog import SkillJob
from kata.trajectory import chasen_live, taught_replay, artifacts, bowl_placement, preview


class KettleDP3Test(TestCase):
    def setUp(self):
        self.catalog = TaskCatalog(Path('/kata/library'))
        self.config = self.catalog.profile_config('sadocompletev2.7','sadocomplete')
        self.rule = self.config['kettle_dp3']

    def test_scope(self):
        task = self.catalog.tasks['sadocompletev2.7']
        s = self.catalog.verified_annotation(task)
        choices = teaching_choices(s,self.config,self.catalog.skills)
        rows,ik = configured_teaching(task,s,choices,self.catalog.skills)
        _,steps = teaching_plan(task,s,choices,rows,ik)
        step, = [x for x in steps if 3 in x['action_ids']]
        self.assertEqual(step['args']['measured_grasp'],'kettle')
        self.assertEqual(step['args']['ik_grasp'],'kettle')
        self.assertEqual((step['args']['first_frame'],step['args']['last_frame']),(330,530))
        self.assertNotIn('kettle_dp3',self.catalog.profile_config('sadocompletev2.6','sadocomplete'))
        self.assertEqual(self.rule['ee_link'],'L_hand_base_ver.6')
        self.assertEqual(self.rule['closure_tolerance_m'], .030)

    def test_left_entry_and_replan(self):
        self.simulate()

    def test_planning_limit_hands_off_to_post_receipt_stillness_check(self):
        self.rule['max_updates'] = 12
        for early in (False, True):
            self.rule['stop_on_no_progress'] = early
            self.assertEqual(self.simulate(stalled=True), 'grasp_check')

    def test_stationary_kettle_waits_for_ten_predictions(self):
        with patch.object(chasen_live, "stationary_window", return_value=dict(converged=True, dwell_ns=300_000_000)):
            self.assertEqual(self.simulate(stalled=True), "stationary")

    def simulate(self, stalled=False):
        predictions = Mock()
        q = np.zeros(38)
        q[19]=-.14
        motion, solver = Mock(),Mock()
        now = [monotonic_ns()]
        def fk(q):
            pose = np.eye(4)
            pose[:3,3] = [q[19],0,.12]
            return np.stack([np.eye(4),pose])
        solver.forward.side_effect = fk
        def solve(goal,start,seed,side):
            self.assertEqual(side,1)
            out=np.ones(38)
            out[19:26]=start[19:26]
            out[19]=goal[0,3]
            return out,None
        solver.solve.side_effect = solve
        handle = np.tile([0.,0.,.11],(1200,1))
        initial_stamp = now[0]
        def ask(key,**kwargs):
            if key=='read-joints':
                return dict(joints=q.tolist(),stamp=now[0],history=[])
            if key=='observe-grasp-kettle':
                return dict(monotonic_ns=now[0],session_id='s',xyz_m=[0,0,0],
                            quality=dict(table_plane=dict(normal=[0,0,1],plane_offset=.05)))
            if key=='observe-kettle-cloud':
                self.assertEqual(kwargs['session_id'], 's')
                first = kwargs['after_ns'] == initial_stamp
                self.assertEqual(kwargs.get('initial_cloud', False), first)
                now[0]=monotonic_ns()
                pts=handle if first else np.vstack([handle,np.tile([-.095,0,.13],(40,1))])
                return dict(monotonic_ns=now[0],session_id='s',xyz_m=[0,0,0],
                            quality=dict(table_plane=dict(normal=[0,0,1],plane_offset=.05)),
                            points=base64.b64encode(pts.astype('<f4').tobytes()))
            self.assertEqual(key,'predict-kettle-dp3')
            predictions()
            self.assertEqual(unpack_pair(kwargs['pair']).shape,(2,1024,3))
            return dict(action=np.tile([-.08,0,.12,1,0,0,0,1,0]+[0]*12,(16,1)).tolist(),sha256=self.rule['sha256'])
        def play(*args,until,**kwargs):
            self.assertEqual(args[0], "taught_reference")
            self.assertFalse(until())
            q[19]=-.10
            self.assertTrue(until())
            motion.last_receipt=dict(command=q.tolist())
            return 1,q.copy()
        def begin(label,start,end,period):
            self.assertEqual(label,'kettle_dp3')
            np.testing.assert_array_equal(end[:19],start[:19])
            np.testing.assert_array_equal(end[26:],start[26:])
            self.assertGreaterEqual(end[19],start[19])
            if not stalled:
                q[:]=end
            return 'segment'
        motion.begin_waypoint.side_effect=begin
        motion.segment.side_effect=play
        motion.waypoint_receipt.side_effect=lambda *a,**k:dict(command=q.tolist())
        job=SkillJob(dict(step=1,inputs={}),ask)
        anchor,frame=chasen_live.initial(job,solver,0,'kettle',config={})
        with TemporaryDirectory() as tmp, patch.object(chasen_live,'step_dir',return_value=Path(tmp)),patch.object(preview,'prediction'):
            guide = np.tile(np.eye(4), (2,1,1))
            guide[:,:3,3] = [[-.10,0,.12],[-.082,0,.12]]
            with patch.object(chasen_live, 'guided_action', wraps=chasen_live.guided_action) as guided:
                result = chasen_live.approach(job,self.config,motion,solver,anchor,frame,[q,q],[0,1],330,None,
                                     guide[-1,:3,3],.015,name='kettle',reference=guide)
                if result == "grasp_check":
                    self.assertGreaterEqual(guided.call_count, 10)
                else:
                    self.assertEqual(predictions.call_count, 10)
                    self.assertEqual(guided.call_count, 10)
                self.assertEqual(motion.begin_waypoint.call_count, guided.call_count)
                self.assertFalse(motion.waypoint_receipt.call_args.kwargs["cut"])
                return result

    def test_stationary_requires_fresh_bounded_positions(self):
        from kata.grasp_geometry import GraspConvergence
        rules = {**self.config['grasp_control'], **self.rule['stationary_closure']}
        solver = Mock()
        def fk(q):
            pose = np.eye(4)
            pose[0,3] = q[19]
            return np.stack([np.eye(4),pose])
        solver.forward.side_effect = fk
        def sample(i, x=.032):
            q = np.zeros(38)
            q[19] = x
            return (i*20_000_000,q)
        def check(rows):
            return chasen_live.stationary_window(gate,rows,solver,1,0)
        gate = GraspConvergence(rules,np.zeros(3),50)
        rows = [sample(i) for i in range(16)]
        self.assertFalse(check(rows)['converged'])
        self.assertIsNone(check(rows))
        self.assertTrue(check([sample(16)])['converged'])
        self.assertFalse(check([sample(20)])['converged'])
        self.assertTrue(check([sample(i,.042) for i in range(21,40)])['converged'])
        self.assertFalse(check([sample(i,.032+.003*(i%2)) for i in range(40,60)])['converged'])

    def test_action03_closure_handoff(self):
        self.check_handoff(None, .030)

    def test_stationary_handoff_rechecks_measured_position(self):
        self.check_handoff('stationary', .030)

    def check_handoff(self, reason, expected_tolerance):
        cfg=self.config
        spec=grasp_window(taught.grasp_profile(cfg,'live'),'kettle')
        with TemporaryDirectory() as tmp, patch.object(taught_replay,'step_dir',return_value=Path(tmp)),patch.object(artifacts,'step_dir',return_value=Path(tmp)):
            taught_replay.prepare(dict(mode='live',step=1),cfg)
            data=taught_replay.load(dict(mode='live',inputs={'plan':1}),cfg)
            q=data[1]
            anchor=dict(target='kettle',side='left',landmark=DEPTH_LANDMARKS['kettle'],frame=cfg['ee_frame'],
                        run_id='test',camera='d435',source='fixed_depth',session_id='s',monotonic_ns=2,
                        sequence=1,xyz_m=spec['reference_object_xyz_m'])
            job=SkillJob(dict(step=1,mode='live',run_id='test',inputs=dict(last_motion_receipt=dict(
                frame=330,sent_ns=1,command=q[330].tolist())),args=dict(first_frame=330,last_frame=530,
                measured_grasp='kettle',ik_grasp='kettle',observe_kettle='kettle')),Mock())
            motion=Mock()
            def approach(*args,**kwargs):
                self.assertEqual(kwargs['name'],'kettle')
                self.assertEqual(args[11], .030)
                path, clock = args[6:8]
                np.testing.assert_allclose(path[0],q[330])
                self.assertTrue(np.all(np.diff(clock)>0))
                self.assertNotIn("training_reference_sha256", self.rule)
                self.assertIn("guidance_sha256", self.rule)
                self.target = kwargs["reference"][-1,:3,3]
                np.testing.assert_allclose(self.target-anchor["xyz_m"],[-.077,.051,.136],atol=.001)
                self.assertFalse(np.allclose(self.target,args[3].forward(path[-1])[1,:3,3]))
                np.testing.assert_allclose(args[10],self.target)
                motion.last_receipt=dict(command=path[-1].tolist(),sent_ns=3)
                return reason
            def closure(label,path,clock,**kwargs):
                self.assertTrue(np.all(np.diff(clock)>0))
                self.assertLess(np.ptp(path[:,19:26],axis=0).max(),1e-8)
                self.assertGreater(np.ptp(path[:,26:38],axis=0).max(),.1)
                motion.last_receipt=dict(command=path[-1].tolist(),sent_ns=4)
            motion.segment.side_effect=closure
            with patch.object(chasen_live,'initial',return_value=(anchor,(np.asarray(anchor['xyz_m']),np.eye(3),None,None))),patch.object(chasen_live,'approach',side_effect=approach),patch.object(preview,'kettle_grasp'),patch.object(bowl_placement,'confirm_recorded_palm',return_value={'converged':True}) as confirm:
                res=taught_replay.replay(job,cfg,None,motion=motion,prepared=data)
                confirm.assert_called_once()
                np.testing.assert_allclose(confirm.call_args.args[4][:3,3],self.target)
                self.assertEqual(confirm.call_args.args[5],expected_tolerance)
                motion.segment.assert_called_once()
                self.assertEqual(res['last_frame'],530)
