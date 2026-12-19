from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from kata import taught
from kata.grasp_geometry import DEPTH_LANDMARKS, grasp_window
from kata.tasks import TaskCatalog
from kata.skill_dialog import SkillJob
from kata.trajectory import chasen_live, taught_replay, artifacts, bowl_placement


class RightReachTest(TestCase):
    def test_cloth(self):
        self.handoff('chakin',1330,1460,ik_grasp='chakin',observe_utensil='chakin')

    def test_cloth_low_feedback_warns_and_closes_when_still(self):
        def samples(motion, settings, *, after):
            q = np.array(motion.last_receipt["command"])
            for i in range(1, 51):
                yield q, after + i * 20_000_000
        with patch("kata.trajectory.kettle_return.fresh_feedback", side_effect=samples), \
                patch.object(chasen_live, "ee_height", return_value=.0785), \
                patch.object(taught_replay, "recovery_notice") as notice, \
                self.assertLogs(level="WARNING") as logs:
            self.handoff('chakin',1330,1460,ik_grasp='chakin',observe_utensil='chakin')
        self.assertIn("78.5 mm", logs.output[-1])
        notice.assert_called_once()
        self.assertTrue(notice.call_args.args[1].startswith("警告："))

    def test_low_feedback_does_not_close_on_cancel(self):
        with patch("kata.trajectory.kettle_return.fresh_feedback", side_effect=InterruptedError), \
                self.assertRaises(InterruptedError):
            self.handoff('chakin',1330,1460,floor=-.025,ik_grasp='chakin',observe_utensil='chakin')

    def test_cloth_descent_limit(self):
        cfg = TaskCatalog(Path('/kata/library')).profile_config('sadocompletev2.7','sadocomplete')
        frame = (np.zeros(3), np.eye(3), (-.034, np.zeros((2,3))), None)
        current = np.eye(4)
        current[2,3] = .055
        goal = current.copy()
        goal[2,3] -= .005
        chasen_live.limit_descent(goal, current, .089, frame, cfg['chakin_dp3'])
        self.assertAlmostEqual(chasen_live.ee_height(goal[:3,3], frame), .087)

    def test_lid(self):
        self.handoff('caddy',2120,2281)

    def handoff(self,name,first,last,floor=-.034,**args):
        cfg=TaskCatalog(Path('/kata/library')).profile_config('sadocompletev2.7','sadocomplete')
        xyz=(taught.caddy_reference(cfg)['lid_xyz_m'] if name=='caddy' else
             grasp_window(taught.grasp_profile(cfg,'live'),name)['reference_object_xyz_m'])
        anchor=dict(target=name,side='right',landmark=DEPTH_LANDMARKS[name],frame=cfg['ee_frame'],
                    run_id='test',camera='d435',source='fixed_depth',session_id='s',monotonic_ns=2,
                    sequence=1,xyz_m=xyz)
        with TemporaryDirectory() as tmp, patch.object(taught_replay,'step_dir',return_value=Path(tmp)),patch.object(artifacts,'step_dir',return_value=Path(tmp)):
            taught_replay.prepare(dict(mode='live',step=1),cfg)
            data=taught_replay.load(dict(mode='live',inputs={'plan':1}),cfg)
            q=data[1]
            job=SkillJob(dict(step=1,mode='live',run_id='test',inputs=dict(last_motion_receipt=dict(
                frame=first,sent_ns=1,command=q[first].tolist())),args=dict(first_frame=first,last_frame=last,**args)),Mock())
            motion=Mock()
            def segment(label,path,clock,**kwargs):
                motion.last_receipt=dict(command=path[-1].tolist(),sent_ns=4)
            motion.segment.side_effect=segment
            def reach(*a,**kw):
                self.assertEqual(kw['name'],name)
                np.testing.assert_allclose(kw['reference'][-1,:3,3],a[10])
                self.goal=a[10]
                segment('switch',a[6],a[7])
            def confirm(*a,**kw):
                np.testing.assert_allclose(a[4][:3,3],self.goal)
                return dict(measured_xyz_m=self.goal.tolist(),converged=True)
            with (patch.object(chasen_live,'initial',return_value=(anchor,(np.array(xyz),np.eye(3),(floor, None),None))),
                  patch.object(chasen_live,'approach',side_effect=reach) as approach,
                  patch.object(taught_replay,'wait_for_grasp',side_effect=lambda *a, **kw:(np.array(motion.last_receipt['command']),5)),
                  patch('kata.trajectory.cup_fingers.wait_for_thumb'),
                  patch.object(bowl_placement,'confirm_recorded_palm',side_effect=confirm)):
                result=taught_replay.replay(job,cfg,None,motion=motion,prepared=data)
                approach.assert_called_once()
                self.assertEqual(result['last_frame'],last)
                self.assertIn('fixed_'+name,result['outputs'])
                if name=='caddy':
                    self.assertIn('caddy_guard',motion.segment.call_args.kwargs)
                else:
                    self.assertIn('chakin_in_palm',result['outputs'])
