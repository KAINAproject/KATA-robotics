import base64
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kata.chasen_dp3 import pack_pair, unpack_pair
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.skill_dialog import SkillJob
from kata.task_plan import configured_teaching, teaching_choices, teaching_plan
from kata.tasks import TaskCatalog
from kata.trajectory import chasen_live as live


class ChasenDP3Test(unittest.TestCase):
    def setUp(self):
        self.catalog = TaskCatalog(Path('/kata/library'))
        self.config = self.catalog.profile_config('sadocompletev2.7','sadocomplete')
        self.rule = self.config['chasen_dp3']

    def test_plan(self):
        self.assertNotIn('chasen_dp3',self.catalog.profile_config('sadocompletev2.6','sadocomplete'))
        task = self.catalog.tasks['sadocompletev2.7']
        source = self.catalog.verified_annotation(task)
        choices = teaching_choices(source,self.config,self.catalog.skills)
        action,ik = configured_teaching(task,source,choices,self.catalog.skills)
        _,steps = teaching_plan(task,source,choices,action,ik)
        step, = [s for s in steps if 11 in s['action_ids']]
        self.assertEqual(step['args']['measured_grasp'],'chasen')
        self.assertEqual(step['args']['ik_grasp'],'chasen')
        self.assertEqual(step['args']['first_frame'],1600)
        self.assertTrue({'predict-chasen-dp3','observe-chasen-cloud','cut-motion'} <=
                        set(self.catalog.skills[step['skill']]['uses']))

    def simulate(self, counts, latency_ms=40, contact=.044, stationary=False, delayed=False, axes=None, name="chasen", entry_speed=0.,
                 dispatch_delays=None, stop_on_retry=False, review=None):
        time = [monotonic_ns()]
        self.labels = []
        self.segments = []
        self.calls = 0
        self.requests = []
        self.stages = []
        self.cuts = []
        self.completions = []
        self.active = None
        now = [time[0]]
        motion,solver = Mock(),Mock()
        def advance(seconds):
            now[0] += round(seconds*1e9)
            if self.active is not None and not stationary:
                key, start, end, begin, period = self.active
                q[:] = start + (end-start)*min(1., (now[0]-begin)/1e9/period)
        motion.stop.wait.side_effect = advance
        q = np.zeros(38)
        q[0] = .065
        arm_index = 19 if name in ('left-cup', 'kettle') else 0
        q[arm_index] = .065
        prior = q.copy()
        prior[arm_index] += entry_speed*.1
        motion.before_cut = (prior, .1)
        self.replay_predictions = []
        self.observations = []
        self.reviews = []
        self.speeds = []
        solver.forward.side_effect = lambda joints: np.array([np.eye(4)+np.outer([joints[arm_index],0,0,0],[0,0,0,1])] * 2)
        def solve(goal,ref,seed,hand,**kwargs):
            result=ref.copy()
            result[arm_index]=goal[0,3]
            return result,None
        solver.solve.side_effect=solve
        def ask(skill,**args):
            if skill == "assess-task-readiness":
                self.assertIsNone(self.active)
                self.reviews.append(args["recheck_id"])
                advance(2.)
                return dict(decision=review)
            if skill=='read-joints':
                history = [(time[0]-i*20_000_000,q.tolist()) for i in range(round(50 / self.rule['replan_hz']),0,-1)] if stationary else []
                sample = q.copy()
                if self.calls < getattr(self, "lag_cycles", 0):
                    sample[4] -= np.deg2rad(4.8)
                return dict(history=history,stamp=time[0],joints=sample.tolist())
            if skill==f'observe-{name}-cloud':
                self.observations.append((args['after_ns'], self.active is not None))
                if stop_on_retry and self.calls == 2:
                    raise InterruptedError("停止しました")
                advance(.02)
                time[0]=now[0]
                self.last_observation = now[0]
                count = next(counts)
                pts=np.vstack([np.zeros((1100,3)),np.tile([.05,0,.03 if name != "chasen" else 0],(count or 0,1))]).astype('<f4')
                if count is None:
                    pts = pts[:0]  # No hand or object visible.
                if name == 'kettle':
                    pts[1100:, 2] = .06
                if name.endswith('-cup'):
                    # Keep the background outside the simulated palm box.
                    pts[:1100, 1] = .09
                    pts[1100:, 0] = q[arm_index] - .01
                return dict(points=base64.b64encode(pts.tobytes()),monotonic_ns=time[0],session_id='s')
            self.assertEqual(skill,f'predict-{name}-dp3')
            self.assertEqual(unpack_pair(args['pair']).shape,(2,1024,3))
            self.requests.append((now[0],self.active is not None))
            self.calls+=1
            if dispatch_delays and self.calls in dispatch_delays:
                advance(dispatch_delays[self.calls]/1000)
                self.assertGreater(now[0], args["deadline_ns"])
                return {"expired": True}
            advance((latency_ms if self.calls==2 else 40)/1000)
            self.stages.append(args.get('pregrasp', False))
            policy = self.rule['pregrasp'] if self.stages[-1] else self.rule
            if self.rule.get('endpoint_only'):
                return dict(endpoint_xyz_m=[self.predicted_x,0,0],table_xy_m=[0,0],sha256=policy['sha256'])
            if policy.get('table_xy') == 'cup_pose':
                return dict(action=[getattr(self,'predicted_x',.04),0,0,1,0,0,0,1,0],sha256=policy['sha256'])
            return dict(action=np.tile([getattr(self, 'predicted_x', .04),0,0,1,0,0,0,1,0]+[0]*12,(16,1)).tolist(),
                        table_xy_m=[0,0], sha256=policy['sha256'])
        def play(label,path,stamps,**args):
            self.labels.append(label)
            self.segments.append(np.asarray(path).copy())
            motion.last_receipt=dict(command=q.tolist())
            if 'until' in args:
                for _ in range(6 if name.endswith('-cup') or name == 'caddy' else 2):
                    if args['until']():
                        self.replay_predictions.append(self.calls)
                        return 1,q
                return None
        def begin(label,start,end,period):
            self.assertIsNone(self.active)
            if "approach_speed_m_s" in self.rule:
                dt = 1/self.config['execution']['command_hz']
                np.testing.assert_allclose(start-q,(end-start)*dt/period,atol=1e-10)
            else:
                np.testing.assert_allclose(start,q,atol=1e-10)
            untouched = np.r_[0:arm_index,arm_index+7:38]
            np.testing.assert_array_equal(end[untouched],q[untouched])
            self.speeds.append((start[arm_index]-end[arm_index])/period)
            self.assertLessEqual(abs(end[arm_index]-q[arm_index]), max(.005,entry_speed*.2)+1e-6)
            self.assertLessEqual(period,.2)
            self.labels.append(label)
            self.active=(len(self.labels),start.copy(),end.copy(),now[0],period)
            return len(self.labels)
        def receipt(key,cut):
            if not cut:
                advance(self.active[-1])
                self.completions.append(now[0])
                if delayed and len(self.completions) == 1:
                    q[:] = self.active[2]
            self.assertEqual(key,self.active[0])
            period_sent = self.active[-1]
            self.cuts.append(q.copy())
            self.active=None
            return dict(command=q.tolist(),sent_ns=now[0],done=True,elapsed=period_sent)
        motion.begin_waypoint.side_effect=begin
        motion.waypoint_receipt.side_effect=receipt
        motion.segment.side_effect=play
        job=SkillJob(dict(step=1,mode="live"),ask)
        if review:
            job["run_id"] = "test"
            self.enterContext(patch.object(live.recovery, "monotonic_ns", lambda: now[0]))
        self.contact = np.array([contact,0.,0.])
        floor = -.09
        if name == 'kettle':
            from scipy.spatial import cKDTree
            floor = (np.array([.0, .0, .06]), cKDTree(np.zeros((1,3))))
        if name in ('chakin', 'caddy'):
            from scipy.spatial import cKDTree
            floor = (floor, cKDTree(np.zeros((1,3))))
        path, stamps = [q.copy(), np.zeros_like(q)], [0., 1.]
        if getattr(self, 'entry_stop', None):
            path = np.tile(q, (5, 1))
            path[:, 0] = np.linspace(.065, contact, 5)
            stamps = np.linspace(0., 2., 5)
        with TemporaryDirectory() as tmp,patch.object(live,'log_recognition') as self.correction_log,patch.object(live,'monotonic_ns',side_effect=lambda:now[0]),patch.object(live,'step_dir',return_value=Path(tmp)),patch.object(live.preview,'prediction') as self.preview:
            return live.approach(job,self.config,motion,solver,dict(session_id='s',monotonic_ns=time[0]),
                          (np.zeros(3),np.eye(3) if axes is None else axes,floor,np.zeros((1024,3))),path,stamps,1600,None,
                          self.contact,self.rule.get('closure_tolerance_m', .015),
                          name=name, entry_stop=getattr(self, 'entry_stop', None),
                          reference=np.eye(4)[None] if self.rule.get('endpoint_only') else getattr(self, 'guide', None))

    def test_caddy_waits_for_ten_predictions_at_target(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.rule = self.config['caddy_dp3']
        self.predicted_x = .065
        self.simulate(iter([80]*20), contact=.065, stationary=True, name='caddy')
        self.assertEqual(self.calls, 10)

    def test_caddy_rejects_isolated_entry_and_recovers_after_cut(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.rule = self.config['caddy_dp3']
        self.rule['max_updates'] = 2
        with patch.object(live, 'write') as log:
            self.simulate(iter([36, 0, 64, 80, 32, 0, 0, 80]), name='caddy')
        rows = log.call_args.args[1]
        self.assertEqual([r['entry_streak'] for r in rows[:4]], [0, 0, 1, 2])
        self.assertTrue(rows[3]['switch'])
        self.assertEqual(rows[-1]['hand_retry'], 2)
        self.assertEqual(self.calls, 2)
        self.assertFalse(self.observations[-1][1])
        self.assertNotIn('caddy_ik_fallback', self.labels)

    def test_caddy_finishes_ik_if_hand_stays_missing(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.rule = self.config['caddy_dp3']
        for prior in ([], [32]):
            with self.subTest(prior=prior):
                result = self.simulate(iter([64, 64, *prior, 0, 0, 0, 15, 0, 64, 63, 64, 0, 0]), name='caddy')
                self.assertEqual(result, 'ik')
                self.assertIsNone(self.active)
                self.assertEqual(self.calls, len(prior))
                self.assertEqual(self.labels[-1], 'caddy_ik_fallback')

    def test_caddy_reenters_dp3_during_ik_on_two_new_frames(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.rule = self.config['caddy_dp3']
        self.rule['max_updates'] = 2
        with patch.object(live, 'write') as log:
            self.simulate(iter([64, 80, 64, 0, 0, 0, 0, 64, 63, 64, 65, 80]), name='caddy')
        self.assertEqual(self.labels[-3:], ['caddy_dp3', 'caddy_ik_fallback', 'caddy_dp3'])
        rows = log.call_args.args[1]
        self.assertEqual(rows[6]['hand_retry'], 3)
        self.assertEqual(rows[6]['fallback'], 'ik')
        self.assertEqual([r['entry_streak'] for r in rows[7:11]], [1, 0, 1, 2])
        self.assertEqual(rows[10]['reentry'], 1)
        self.assertGreater(rows[11]['ns'], rows[10]['ns'])
        self.assertEqual(self.calls, 2)

    def test_caddy_keeps_ik_when_entry_is_never_stable(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.rule = self.config['caddy_dp3']
        self.assertEqual(self.simulate(iter([36, 0, 63, 64, 0, 0]), name='caddy'), 'ik')
        self.assertEqual(self.calls, 0)

    def test_utensils_resume_dp3_from_ik(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        for name in ('chasen', 'chakin', 'kettle'):
            with self.subTest(name=name):
                self.rule = self.config[name + '_dp3']
                self.rule['max_updates'] = 2
                with patch.object(live, 'write') as log:
                    self.predicted_x = .030
                    self.simulate(iter([50, 50, 0, 16, 18, 60]), name=name, contact=.025)
                self.assertEqual(self.labels[-3:], [name+'_dp3', name+'_ik_fallback', name+'_dp3'])
                self.assertEqual(log.call_args.args[1][-2]['reentry'], 1)
                self.assertEqual(self.calls, 2)

    def test_both_bowls_resume_dp3_after_three_consecutive_frames(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.guide = np.tile(np.eye(4), (2, 1, 1))
        self.guide[:, 0, 3] = [.065, .044]
        for side in ('right', 'left'):
            with self.subTest(side=side):
                self.rule = self.config[side + '_cup_dp3']
                self.rule['max_updates'] = 2
                with patch.object(live, 'write') as log:
                    self.simulate(iter([101]*3 + [60] + [0]*4 + [100,99,100,101,102,60]), name=side+'-cup')
                self.assertEqual(self.labels[-3:], [side+'-cup_dp3', side+'_cup_ik_fallback', side+'-cup_dp3'])
                rows = log.call_args.args[1]
                self.assertEqual([r['entry_streak'] for r in rows if r.get('ik_replay')], [1,0,1,2,3])
                self.assertEqual(self.calls, 2)

    def test_chakin_entry_stops_short_and_ik_resumes_to_contact(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.rule = self.config['chakin_dp3']
        self.entry_stop = 3
        result = self.simulate(iter([30, 0, 0, 0]), name='chakin')
        self.assertEqual(result, 'ik')
        self.assertEqual(self.labels, ['chakin_training_reference', 'chakin_ik_fallback'])
        entry, fallback = self.segments
        self.assertEqual(len(entry), self.entry_stop)
        self.assertGreater(entry[-1, 0], self.contact[0])
        self.assertAlmostEqual(fallback[-1, 0], self.contact[0])
        with self.assertRaisesRegex(GraspNotConverged, "手が入らない"):
            self.simulate(iter([0, 0]), name='chakin')
        self.assertEqual(self.labels, ['chakin_training_reference'])

    def test_live_stationary_handoff(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.guide = np.tile(np.eye(4), (4, 1, 1))
        self.guide[:, 0, 3] = np.linspace(.065, .044, 4)
        self.predicted_x = .044
        for name in ('right-cup', 'left-cup', 'chakin', 'chasen'):
            with self.subTest(name=name):
                self.rule = self.config[name.replace('-', '_')+'_dp3']
                if name == 'chasen':
                    self.rule['endpoint_left_m'] = 0.  # fixture only models X
                with patch.object(live.preview, "convergence") as publish:
                    self.assertEqual(self.simulate(iter([150]*40), name=name), 'stable_prediction')
                if name == "chakin":
                    self.assertGreater(publish.call_count, 1)
                    for call in publish.call_args_list:
                        self.assertEqual(call.args[3], self.rule["closure_tolerance_m"])
                        self.assertEqual(call.kwargs["metric"], "把持目標誤差")
                self.assertGreaterEqual(self.calls, 10)
                self.assertTrue(self.completions)
                self.assertIsNone(self.active)

    def test_prediction_window_and_post_command_feedback(self):
        from kata.trajectory import kettle_return
        cfg = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        window = []
        ready = [live.prediction_ready(window, [x,0,0], .01, {}) for x in [0,.007,.014,.012]]
        self.assertEqual(ready, [False,False,False,True])
        motion, solver = Mock(), Mock()
        motion.last_receipt = dict(command=[0.]*38, sent_ns=100)
        solver.forward.side_effect = lambda q: np.stack([np.eye(4)+np.outer([q[0],0,0,0],[0,0,0,1])]*2)
        for name in ('right-cup', 'left-cup', 'chakin', 'chasen'):
            for offset, speed in [(.022, 0), (.046, 0), (.021, .001)]:
                samples = [([offset+i*speed], 100+i*20_000_000) for i in range(1,22)]
                args = cfg, motion, solver, int(name=='left-cup'), name, np.zeros(3)
                with patch.object(kettle_return,'fresh_feedback',return_value=samples) as feedback:
                    if speed == 0:
                        self.assertGreaterEqual(live.stationary_feedback(*args)[1], 200_000_100)
                    else:
                        with self.assertRaises(GraspNotConverged):
                            live.stationary_feedback(*args)
                    self.assertEqual(feedback.call_args.kwargs['after'],100)

    def test_cup_inference_overlaps_replay_and_brakes_on_both_sides(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.guide = np.tile(np.eye(4), (24, 1, 1))
        self.guide[:, 0, 3] = np.linspace(.065, 0., 24)
        self.predicted_x = 0.
        for side in ('right', 'left'):
            self.rule = self.config[side + '_cup_dp3']
            self.simulate(iter([150]*60), contact=0., name=side+'-cup', entry_speed=.10)
            self.assertEqual(self.replay_predictions, [1])
            self.assertGreater(self.speeds[0], .07)
            self.assertTrue(np.all(np.diff(self.speeds) <= 1e-9))
            self.assertLess(self.speeds[-1], .03)
            self.assertIsNone(self.active)

    def test_bowl_entry_resets_on_single_low_frame(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.guide = np.tile(np.eye(4), (2, 1, 1))
        for side in ('right', 'left'):
            self.rule = self.config[side + '_cup_dp3']
            result = self.simulate(iter([28, 100, 150, 99, 101, 102]), name=side + '-cup')
            self.assertEqual(result, 'ik')
            self.assertEqual(self.calls, 0)

    def test_bowl_checks_guided_distance_before_motion(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.rule = self.config['right_cup_dp3']
        self.predicted_x = .04  # Closed palm target near the end of the guide.
        self.guide = np.tile(np.eye(4), (4, 1, 1))
        self.guide[:, 0, 3] = np.linspace(.065, .044, 4)
        self.simulate(iter([100, 120, 99, 100, 101, 100] + [55]*20), name='right-cup')
        self.assertIn('right-cup_dp3', self.labels)
        self.guide[:, 0, 3] += .2
        with self.assertLogs(level="WARNING") as messages:
            result = self.simulate(iter([100, 120, 99, 100, 101, 100] + [55]*20), name='right-cup')
        self.assertIn("B07", messages.output[-1])
        self.assertEqual(result, "grasp_check")
        self.assertEqual(self.labels, ['taught_reference', 'right_cup_ik_fallback'])

    def test_rejected_rotation_never_enters_the_waypoint_queue(self):
        self.cup_delay_fixture("right")
        rotation = np.diag([-1., -1., 1.])
        with patch.object(live, "cup_endpoint", return_value=(self.guide[-1,:3,3], rotation)), self.assertLogs() as log:
            result = self.simulate(iter([150]*6), name="right-cup")
        self.assertIn("B08", log.output[-1])
        self.assertEqual(result, "grasp_check")
        self.assertEqual(self.labels, ["taught_reference", "right_cup_ik_fallback"])

    def test_gap_and_empty_update_budget_rejoin_from_the_receipt(self):
        self.config = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        for code, updates in (("D10", 2), ("D14", 0)):
            with self.subTest(code=code), self.assertLogs() as log:
                self.rule = self.config["kettle_dp3"]
                self.rule.update(max_prediction_gap_m=.001, max_updates=updates)
                self.assertEqual(self.simulate(iter([50]*6), name="kettle", contact=.005), "ik")
                self.assertIn(code, log.output[-1])
                self.assertEqual(self.labels, ["taught_reference", "kettle_ik_fallback"])
                np.testing.assert_array_equal(self.segments[-1][0], self.segments[0][0])
                np.testing.assert_array_equal(self.segments[-1][-1, :19], self.segments[0][0, :19])

    def test_long_correction_sends_only_a_speed_limited_slice(self):
        self.config["utensil_feedback"]["joint_speed_rad_s"] = .001
        self.rule["max_updates"] = 2
        with self.assertLogs() as log:
            self.simulate(iter([50]*6))
        self.assertEqual(sum("D11" in message for message in log.output), 1)
        self.assertEqual(len(self.speeds), 2)
        self.assertLessEqual(max(map(abs, self.speeds)), .001001)

    def test_low_solve_or_midpoint_discards_dp3_and_checks_the_ik_path(self):
        self.rule["min_ee_height_m"] = .085
        for code in ("D12", "D13"):
            def height(xyz, frame):
                # Only the first proposed midpoint lies below the table clearance.
                if code == "D13" and .060001 < xyz[0] < .064999:
                    return .080
                return .090
            with self.subTest(code=code), self.assertLogs() as log, \
                    patch.object(live, "limit_descent", return_value=.092 if code == "D12" else .087), \
                    patch.object(live, "ee_height", side_effect=height):
                self.assertEqual(self.simulate(iter([50]*6)), "ik")
                self.assertIn(code, log.output[-1])
                self.assertEqual(self.labels, ["taught_reference", "chasen_ik_fallback"])

    def test_stationary_cups_hand_off_beyond_warning_threshold(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.guide = np.tile(np.eye(4), (4, 1, 1))
        self.guide[:, 0, 3] = np.linspace(.065, .05462, 4)
        for side, error in [('right',.01038),('left',.01038),('right',.0151),('left',.0151)]:
            self.rule = self.config[side+'_cup_dp3']
            self.rule["stationary_handoff"] = False  # Legacy profile behavior.
            self.predicted_x = .065-error
            result = self.simulate(iter([150]*30),stationary=True,name=side+'-cup')
            self.assertEqual(result, "stationary")
            self.assertIsNone(self.active)
            self.assertEqual(self.calls,10)
            self.assertGreaterEqual(self.requests[-1][0]-self.requests[0][0],200_000_000)
            self.assertEqual(self.rule['closure_tolerance_m'],.010)

    def test_stalled_bowl_hands_off_to_grasp_check_after_cut(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.guide = np.tile(np.eye(4), (4, 1, 1))
        self.guide[:, 0, 3] = np.linspace(.065, .044, 4)
        for side in ('right', 'left'):
            self.rule = self.config[side + '_cup_dp3']
            self.rule["stationary_handoff"] = False  # Legacy profile behavior.
            for limit in (20, 12, 5):
                self.rule['max_updates'] = limit
                result = self.simulate(iter([150]*20), stationary=True, name=side + '-cup')
                self.assertEqual(result, "stationary" if limit >= 10 else "grasp_check")
                self.assertIsNone(self.active)
                self.assertLessEqual(self.calls, limit)
                self.assertEqual(len(self.completions), 1)

    def test_bowl_reacquires_before_next_prediction(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.rule = self.config['right_cup_dp3']
        self.guide = np.tile(np.eye(4), (12, 1, 1))
        self.guide[:, 0, 3] = np.linspace(.065, 0., 12)
        self.predicted_x = 0.
        self.simulate(iter([100, 101, 102, 64, 88, 0, 8, 16] + [30]*40), contact=0., name='right-cup')
        self.assertGreater(self.calls, 10)
        self.assertFalse(self.requests[2][1])
        self.assertGreaterEqual(self.requests[2][0] - self.requests[1][0], 300_000_000)
        self.assertIsNone(self.active)

    def test_bowl_persistent_loss_cuts_before_ik_without_blind_prediction(self):
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.guide = np.tile(np.eye(4), (2, 1, 1))
        self.guide[:, 0, 3] = [.065, .044]
        for side in ('right', 'left'):
            self.rule = self.config[side + '_cup_dp3']
            result = self.simulate(iter([100, 101, 102, 64, 0, 0, 0, 15] + [0]*6), name=side + '-cup')
            self.assertEqual(result, 'ik')
            self.assertEqual(self.calls, 1)
            self.assertEqual(len(self.cuts), 1)
            self.assertIsNone(self.active)

    def test_right_endpoint_routes(self):
        for task in ('sadocompletev3', 'sadocompletev3.1'):
            self.config = self.catalog.profile_config(task, 'sadocomplete')
            for name in ('chakin', 'caddy'):
                with self.subTest(task=task, name=name):
                    self.rule = self.config[name + '_dp3']
                    self.assertFalse(self.rule.get('endpoint_only'))
                    self.assertEqual((self.rule['horizon'], self.rule['lookahead'], self.rule['replan_hz']), (16, 4, 10))

    def endpoint_chakin_fixture(self):
        # Retain coverage for archived single-endpoint runs.
        self.config = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        self.rule = self.config['chakin_dp3']
        self.rule.update(endpoint_only=True, replan_hz=5, closure_tolerance_m=.010,
                         min_ee_height_m=.080, epoch=7, table_xy="jitter",
                         checkpoint="chakin-vs-5c684ca8da0e.pt",
                         sha256="5c684ca8da0efa5633836efb299e9894a11b4d62252a0da9c4fa7986fc99d4d6")
        self.rule["finger_recording"].pop("approach_sha256")
        self.rule["stationary_closure"]["settled_radius_m"] = .015

    def test_chakin_stalled_guide_drains_then_requires_fresh_feedback(self):
        self.config = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        self.rule = self.config["chakin_dp3"]
        self.predicted_x = .065
        with patch.object(live, "write") as log:
            result = self.simulate(iter([30]*20), contact=.025, stationary=True, name="chakin")
        self.assertEqual(result, "stable_prediction")  # Routes through stationary_feedback.
        self.assertEqual(len(self.completions), 1)
        self.assertIsNone(self.active)
        row = log.call_args.args[1][-1]
        self.assertEqual(row["closure_reason"], "stationary")
        self.assertAlmostEqual(row["command_remaining_m"], .040)
        self.assertGreaterEqual(row["stationary_dwell_ns"], 200_000_000)
        self.assertEqual(row["prediction_count"], 3)
        self.assertEqual(self.rule["stationary_closure"]["settled_radius_m"], .025)

    def test_chakin_stall_or_budget_hands_off_to_fresh_measurements(self):
        self.config = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        self.rule = self.config["chakin_dp3"]
        self.rule["max_updates"] = 10
        self.predicted_x = .065
        for contact, history in ((.019, True), (.025, False)):
            with self.subTest(contact=contact, history=history):
                result = self.simulate(iter([30]*15), contact=contact, stationary=history, name="chakin")
                self.assertEqual(result, "stable_prediction" if history else "grasp_check")
                self.assertEqual(len(self.completions), 1)
                self.assertIsNone(self.active)

    def test_chakin_stall_uses_only_measured_palm(self):
        from kata.grasp_geometry import GraspConvergence
        solver = Mock()
        solver.forward.side_effect = lambda q: np.array([np.eye(4) + np.outer([q[0],0,0,0], [0,0,0,1])])
        for palm_step in (0., .0002):
            gate = GraspConvergence(dict(self.config["grasp_control"], settled_radius_m=.010,
                                         settled_spread_m=.0015, settled_seconds=.2), np.zeros(3), 50)
            history = [(i*20_000_000, [.040-i*palm_step] + [0.]*37) for i in range(1, 15)]
            check = live.stationary_window(gate, history, solver, 0, 0)
            self.assertEqual(check["converged"], palm_step == 0.)

    def test_chakin_still_inside_10mm_skips_forearm_wait(self):
        self.config = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        self.rule = self.config["chakin_dp3"]
        self.rule["stationary_handoff"] = False  # Legacy profile behavior.
        self.predicted_x = .065
        self.lag_cycles = 100
        with patch.object(live, "write") as log, patch.object(live.preview, "convergence") as publish:
            result = self.simulate(iter([30]*15), contact=.056, stationary=True, name="chakin")
        self.assertAlmostEqual(publish.call_args.args[2], .009)
        self.assertEqual(publish.call_args.args[3], self.rule["closure_tolerance_m"])
        self.assertEqual(result, "stationary")  # The caller must still confirm post-send stillness.
        self.assertFalse(any(row.get("forearm_wait") for row in log.call_args.args[1]))

    def test_chakin_crossing_10mm_does_not_restart_dwell(self):
        from kata.grasp_geometry import GraspConvergence
        gate = GraspConvergence(dict(self.config["grasp_control"], settled_radius_m=.010,
                                     settled_spread_m=.003, settled_seconds=.3), [0., 0., 0.], 50)
        solver = Mock()
        def pose(q):
            matrix = np.eye(4)
            matrix[0, 3] = q[0]
            return matrix[None]
        solver.forward.side_effect = pose
        history = [(i * 20_000_000, [.0101 if i == 12 else .0099] + [0.] * 37) for i in range(1, 29)]
        self.assertTrue(live.stationary_window(gate, history[:-1], solver, 0, 0)["converged"])
        self.assertTrue(live.stationary_window(gate, history, solver, 0, 0)["converged"])

    def test_chakin_just_outside_10mm_does_not_wait_for_forearm(self):
        self.config = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        self.rule = self.config["chakin_dp3"]
        self.rule["stationary_handoff"] = False  # Legacy profile behavior.
        self.predicted_x = .065
        self.lag_cycles = 15
        self.simulate(iter([30]*30), contact=.0549, stationary=True, name="chakin")
        self.assertLess(self.calls, self.lag_cycles)

    def test_chakin_hands_off_despite_integral_residual(self):
        self.config = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        self.rule = self.config["chakin_dp3"]
        self.rule["stationary_handoff"] = False  # Legacy profile behavior.
        self.predicted_x = .065
        self.lag_cycles = 12
        self.rule["stationary_closure"]["settled_seconds"] = .3  # Legacy dwell before integral handoff.
        with patch.object(live, "write") as log:
            result = self.simulate(iter([30]*40), contact=.046, stationary=True, name="chakin")
        self.assertEqual(result, "stationary")
        trace = log.call_args.args[1]
        self.assertFalse(any(row.get("forearm_wait") for row in trace))
        self.assertFalse(any("forearm_integral_rad" in row for row in trace))
        self.assertGreaterEqual(trace[-1]["stationary_dwell_ns"], 300_000_000)

    def test_chakin_reference_uses_nominal_receipt(self):
        self.endpoint_chakin_fixture()
        self.predicted_x = .033
        result = self.simulate(iter([30, 30, 30, 30, 0, 0, 0]), contact=.060, stationary=False, name="chakin")
        self.assertEqual(result, "ik")
        self.assertIn("chakin_ik_fallback", self.labels)
        self.assertGreater(self.calls, 1)
        self.assertIsNone(self.active)

    def test_chakin_rejects_nonfinite_endpoint(self):
        self.endpoint_chakin_fixture()
        self.predicted_x = np.nan
        with self.assertRaises(ObservationUnavailable):
            self.simulate(iter([30]*4), contact=.054, name='chakin')
        self.assertIsNone(self.active)

    def test_direct_from_first_observation(self):
        self.rule['endpoint_only'] = True
        self.predicted_x = .033
        # Already inside the reference tolerance, but outside the AI target.
        self.assertEqual(self.simulate(iter([30]*18),contact=.060,stationary=True),'stationary')
        self.assertGreaterEqual(len(self.stages), 3)
        self.assertFalse(any(self.stages))
        self.assertEqual(len(self.completions), 1)
        self.assertGreaterEqual(self.last_observation-self.requests[0][0],300_000_000)
        np.testing.assert_allclose(self.contact, [.033, 0., 0.])

    def test_closure_task_offsets_each_endpoint_once_along_local_left(self):
        self.config = self.catalog.profile_config('sadocompletev3', 'sadocomplete')
        self.rule = self.config['chasen_dp3']
        self.assertNotIn('endpoint_left_m', self.catalog.tasks['sadocompletev2.8-xy']['chasen_dp3'])
        self.predicted_x = .057
        axes, _ = live.object_frame(np.zeros(3), dict(normal=[0., .01, .99995], plane_offset=.09))
        self.assertEqual(self.simulate(iter([30]*18), contact=.060, stationary=True, axes=axes), 'stationary')
        self.assertGreater(self.calls, 1)
        self.assertEqual(self.rule['replan_hz'], 5)
        np.testing.assert_array_equal(np.diff([t for t, _ in self.requests]), 200_000_000)
        expected = axes @ [.057, .010, 0.]
        np.testing.assert_allclose(self.contact, expected, atol=1e-10)
        self.assertEqual(self.preview.call_count, self.calls)
        for call in self.preview.call_args_list:
            np.testing.assert_allclose(call.args[2][-1], expected, atol=1e-10)

    def test_closure_accepts_stationary_hand_at_18mm(self):
        self.config = self.catalog.profile_config('sadocompletev3', 'sadocomplete')
        self.rule = self.config['chasen_dp3']
        self.predicted_x = .050
        self.assertEqual(self.simulate(iter([30]*20), contact=.060, stationary=True), 'stationary')

    def test_closure_at_stationary_palm_outside_20mm(self):
        self.config = self.catalog.profile_config('sadocompletev3', 'sadocomplete')
        self.rule = self.config['chasen_dp3']
        self.rule['max_updates'] = 14
        self.predicted_x = .047
        self.assertEqual(self.simulate(iter([30]*20), contact=.060, stationary=True), 'stationary')

    def test_endpoint_outside_reference_stops(self):
        self.rule['endpoint_only'] = True
        self.predicted_x = -.05
        with self.assertRaisesRegex(GraspNotConverged,'参照位置'):
            self.simulate(iter([30]*5))
        self.assertIsNone(self.active)

    def test_pregrasp_waits_for_fresh_stationary_window(self):
        self.rule['pregrasp'] = dict(switch_radius_m=.04, epoch=4, sha256='weighted')
        self.assertEqual(self.simulate(iter([30]*15),contact=.033,stationary=True),'stationary')
        self.assertEqual(len(self.completions), 1)
        self.assertGreaterEqual(self.last_observation-self.requests[0][0],300_000_000)
        self.assertGreaterEqual(self.calls, 3)
        self.assertIsNone(self.active)

    def test_delayed_tracking_drains_once_before_rechecking(self):
        self.rule['pregrasp'] = dict(switch_radius_m=.04, epoch=4, sha256='weighted')
        self.assertEqual(self.simulate(iter([30]*24),contact=.033,stationary=True,delayed=True),'stationary')
        self.assertEqual(len(self.completions), 1)
        self.assertGreater(self.calls, 3)
        self.assertIsNone(self.active)

    def test_stationary_right_hand(self):
        self.assertEqual(self.rule['stationary_closure']['settled_spread_m'], .003)
        self.assertEqual(self.simulate(iter([30]*15),contact=.033,stationary=True),'stationary')
        self.assertEqual([c.args[4] for c in self.correction_log.call_args_list], ["AI補正中", "AI補正終了"])
        self.assertEqual(self.calls,10)
        self.assertIsNone(self.active)
        self.rule['max_updates'] = 6
        self.assertEqual(self.simulate(iter([30]*8),contact=.020,stationary=True), 'grasp_check')

    def test_height_limit_tracks_tilt_and_position_lag(self):
        center = np.array([.42,-.03,-.36])
        axes,floor = live.object_frame(center,dict(normal=[.03,0.,.99955],plane_offset=.437))
        frame = (center,axes,floor,None)
        for height, measured in [(.065,.061),(.049,.048),(.090,.085)]:
            current = np.eye(4)
            current[:3,3] = center + axes[:,2]*(floor+height)
            goal = current.copy()
            goal[:3,3] += axes @ [.003,0.,-.004]
            live.limit_descent(goal,current,measured,frame,self.rule)
            actual = live.ee_height(goal[:3,3],frame)
            self.assertAlmostEqual(actual,{.065:.067,.049:.054,.090:.086}[height])
            self.assertLessEqual(np.linalg.norm(goal[:3,3]-current[:3,3]),.005001)

    def test_low_ee_stops_if_ik_cannot_raise_arm(self):
        self.rule["max_updates"] = 6
        self.rule["min_ee_height_m"] = .095
        with self.assertRaisesRegex(GraspNotConverged,"右EE高さを維持できません"):
            self.simulate(iter([30]*8),contact=.065,stationary=True)

    def test_pregrasp_keeps_bounded_terminal_offset(self):
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[0,0,3] = -.02
        action = np.zeros((16,21))
        for value in (.004, .030, -.030):
            action[3,0] = value
            args = (action, self.rule, poses[-1], poses, np.zeros(3), np.eye(3))
            self.assertEqual(live.guided_action(*args)[0][3,0], 0.)
            adjusted, index = live.guided_action(*args, pregrasp=True)
            self.assertEqual(index, 1)
            self.assertAlmostEqual(adjusted[3,0], np.clip(value, -.008, .008))

    def test_pregrasp_switch_on_measured_distance(self):
        self.rule['pregrasp'] = dict(switch_radius_m=.019, epoch=4, sha256='weighted')
        self.simulate(iter([15,16]+[30]*15))
        self.assertEqual(self.stages, [False, False] + [True]*8)

    def test_entry(self):
        self.simulate(iter([15,16]+[30]*15))
        self.assertEqual(self.calls,10)
        self.assertEqual(self.labels,['taught_reference']+['chasen_dp3']*10)
        self.assertEqual([moving for _,moving in self.requests],[False]+[True]*9)
        np.testing.assert_array_equal(np.diff([t for t,_ in self.requests]),[100_000_000]*9)
        self.assertAlmostEqual(self.cuts[0][0],.0625)
        self.assertIsNone(self.active)

    def test_no_progress_keeps_update_limit(self):
        self.rule['max_updates'] = 12
        self.assertEqual(self.simulate(iter([30]*13), contact=.10), 'grasp_check')
        self.assertEqual(self.calls,12)
        self.assertIsNone(self.active)
        self.rule['stop_on_no_progress'] = True
        self.assertEqual(self.simulate(iter([30]*13), contact=.10), 'grasp_check')

    def test_overrun_does_not_queue_catchup_requests(self):
        self.simulate(iter([16]+[30]*15),latency_ms=220,contact=.035)
        gaps = np.diff([t for t,_ in self.requests])
        np.testing.assert_array_equal(gaps[:3],[100_000_000,240_000_000,100_000_000])
        self.assertTrue(np.all(gaps>=100_000_000))
        self.assertIsNone(self.active)

    def test_lost_while_moving(self):
        self.assertEqual(self.simulate(iter([16,30,0,0,0])), "ik")
        self.assertIn("chasen_ik_fallback", self.labels)
        self.assertEqual(self.correction_log.call_args.args[3],"ik_fallback")
        self.assertEqual(len(self.cuts),1)
        self.assertIsNone(self.active)

    def test_late_prediction_never_submitted(self):
        with self.assertRaises(ObservationUnavailable):
            self.simulate(iter([16,30,30]),latency_ms=450)
        self.assertEqual(self.calls,2)
        self.assertEqual(len(self.cuts),1)
        self.assertIsNone(self.active)

    def test_point_pairs_preserve_policy_input_through_json(self):
        import json
        samples = np.random.default_rng(17).uniform(-.035, .035, (2,1024,3)).astype('<f4')
        packed = json.loads(json.dumps(pack_pair(*samples)))
        self.assertLess(len(json.dumps(packed)), 33000)
        self.assertEqual(unpack_pair(packed).tobytes(), samples.tobytes())
        np.testing.assert_array_equal(unpack_pair(samples.tolist()), samples)
        for data in ({}, {"xyz_f32_le": "!"*32768}, {"xyz_f32_le": "a"*32767 + "="},
                     {"xyz_f32_le": packed["xyz_f32_le"][:-4]}):
            with self.assertRaises(ValueError):
                unpack_pair(data)
        samples[0,0,1] = np.nan
        with self.assertRaises(ValueError):
            pack_pair(*samples)

    def cup_delay_fixture(self, side="left"):
        self.config = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        self.rule = self.config[side+"_cup_dp3"]
        self.guide = np.tile(np.eye(4), (4,1,1))
        self.guide[:,0,3] = np.linspace(.065, .044, 4)
        self.predicted_x = .044
        self.assertEqual(self.config["cameras"]["max_age_ms"], 400)

    def test_late_cup_dispatch_cuts_and_starts_a_new_window(self):
        for side in ("left", "right"):
            self.cup_delay_fixture(side)
            with self.subTest(side=side), patch.object(live, "write") as log:
                result = self.simulate(iter([150]*40), name=side+"-cup", dispatch_delays={2:581.2})
                self.assertEqual(result, "stable_prediction")
                rows = log.call_args.args[1]
                i, = [i for i,r in enumerate(rows) if "expired_at" in r]
                stale, new = rows[i:i+2]
                self.assertEqual(stale["expired_at"], "before_dispatch")
                self.assertNotIn("segment_id", stale)
                self.assertNotIn("endpoint_xyz_m", stale)
                self.assertEqual(self.observations[i+1], (stale["reacquire_after_ns"], False))
                self.assertGreater(new["ns"], stale["reacquire_after_ns"])
                self.assertEqual(new["prediction_count"], 1)
                self.assertNotIn("stationary_dwell_ns", new)
                self.assertFalse(self.requests[2][1])
                self.assertIsNone(self.active)

    def test_cup_expiry_at_switch_or_after_inference_drops_prediction(self):
        self.cup_delay_fixture()
        for kw,stage in ((dict(dispatch_delays={1:581}), "before_dispatch"),
                         (dict(latency_ms=703), "after_prediction")):
            with self.subTest(stage=stage), patch.object(live, "write") as log:
                self.assertEqual(self.simulate(iter([150]*40), name="left-cup", **kw), "stable_prediction")
                row, = [r for r in log.call_args.args[1] if "expired_at" in r]
                self.assertEqual(row["expired_at"], stage)
                self.assertNotIn("segment_id", row)
                self.assertNotIn("endpoint_xyz_m", row)
                self.assertIsNone(self.active)

    def test_repeated_cup_expiry_or_cancel_stops_without_grasp(self):
        self.cup_delay_fixture()
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled), self.assertRaises(
                    InterruptedError if cancelled else ObservationUnavailable):
                self.simulate(iter([150]*20), name="left-cup", dispatch_delays={2:581, 3:580},
                              stop_on_retry=cancelled)
            self.assertEqual(self.calls, 2 if cancelled else 3)
            self.assertEqual(self.labels, ["taught_reference", "left-cup_dp3"])
            self.assertFalse(self.completions)
            self.assertIsNone(self.active)

    def test_qwen_rechecks_only_while_holding_and_resets_expired_predictions(self):
        for code, counts, delays in (
                ("B04", [None]*6, {}),
                ("B05", [150]*4, {2:581, 3:580}),
                ("B06", [150]*4 + [None]*4, {})):
            with self.subTest(code=code):
                self.cup_delay_fixture("right")
                result = self.simulate(iter(counts+[150]*40), name="right-cup", dispatch_delays=delays,
                                       review="can_continue")
                self.assertEqual(result, "stable_prediction")
                self.assertEqual(self.reviews, [code])
                self.assertEqual(self.labels.count("taught_reference"), 1)
                self.assertIsNone(self.active)

    def test_expiry_after_authorized_recheck_stops_before_another_command(self):
        self.cup_delay_fixture()
        with self.assertRaises(ObservationUnavailable):
            self.simulate(iter([150]*20), name="left-cup", dispatch_delays={2:581, 3:580, 4:600},
                          review="can_continue")
        self.assertEqual(self.reviews, ["B05"])
        self.assertEqual(self.labels, ["taught_reference", "left-cup_dp3"])
        self.assertIsNone(self.active)

    def test_no_hand(self):
        with self.assertRaises(GraspNotConverged):
            self.simulate(iter([0,15]))
        self.assertEqual(self.calls,0)

    def test_hand_lost(self):
        self.assertEqual(self.simulate(iter([16,0,0,0])), "ik")
        self.assertIn("chasen_ik_fallback", self.labels)
        self.assertEqual(self.calls,0)

    def test_bad_rotation(self):
        with self.assertRaises(ObservationUnavailable):
            live.waypoint(np.zeros((16,21)),np.zeros(3),np.eye(3),np.eye(4),self.rule)

    def test_cut_before_inference_and_on_sensor_error(self):
        from kata.motion_client import RemoteMotion
        from kata.detection import RunSignal
        for fault in [False, True]:
            calls = []
            def ask(skill, **args):
                calls.append(skill)
                return dict(done=skill=='cut-motion',elapsed=.04,command=[0.]*38,sent_ns=monotonic_ns())
            motion = RemoteMotion(SkillJob({},ask),RunSignal())
            def observe():
                if fault:
                    raise ObservationUnavailable('missing frame')
                return True
            def run():
                return motion.segment('taught_reference',np.zeros((2,38)),np.array([0.,1.]),until=observe)
            if fault:
                with self.assertRaises(ObservationUnavailable):
                    run()
            else:
                self.assertEqual(run()[0],.04)
            self.assertEqual(calls,['begin-motion','read-motion','cut-motion'])

    def test_large_prediction_is_step_limited_for_chasen_only(self):
        action = np.tile([.14,0,0,0,1,0,-1,0,0]+[0]*12,(16,1))
        diagnostic = {}
        args = (action,np.zeros(3),np.eye(3),np.eye(4))
        goal = live.waypoint(*args,self.rule,diagnostics=diagnostic)
        self.assertAlmostEqual(diagnostic["prediction_gap_m"],.14)
        self.assertAlmostEqual(diagnostic["prediction_angle_rad"],np.pi/2)
        self.assertAlmostEqual(np.linalg.norm(goal[:3,3]),.005)
        self.assertAlmostEqual(np.arctan2(goal[1,0],goal[0,0]),.035)
        with self.assertRaisesRegex(GraspNotConverged,"離れ過ぎ"):
            live.waypoint(*args,self.config["kettle_dp3"])
        action[:,3:9] = 0
        with self.assertRaises(ObservationUnavailable):
            live.waypoint(*args,self.rule)

    def test_absolute_pose_uses_initial_object_axes(self):
        goal = np.tile([.003,0,0,1,0,0,0,1,0]+[0]*12,(16,1))
        current = np.eye(4)
        current[:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
        current[:3,3] = [.4,-.02,-.36]
        pred = live.waypoint(goal,current[:3,3],current[:3,:3],current,self.rule)
        np.testing.assert_allclose(pred[:3,3],[.4,-.017,-.36])
        np.testing.assert_allclose(pred[:3,:3],current[:3,:3])


class TrainingReferenceTest(unittest.TestCase):
    def test_approach_and_grip_share_training_target(self):
        self.check_handoff(None, .015)

    def test_stationary_grip_rechecks_right_palm(self):
        self.check_handoff('stationary', .015, measured_height=.0582)
        with self.assertLogs(level="WARNING") as logs:
            self.check_handoff('stationary', .015, measured_height=.055)

        self.assertIn("警告：茶筅", logs.output[-1])

    def test_height_rechecked_before_closing(self):
        with self.assertLogs(level="WARNING") as logs:
            self.check_handoff(None, .015, measured_height=.060)

        self.assertIn("60.0 mm", logs.output[-1])

    def test_xy_approach_without_extra_forward_shift(self):
        self.check_handoff(None, .015, xy=True)

    def check_handoff(self, reason, expected_tolerance, measured_height=.062, xy=False):
        from kata.grasp_geometry import DEPTH_LANDMARKS
        from kata.trajectory import taught_replay as replay, artifacts, bowl_placement

        task = 'sadocompletev2.8-xy' if xy else 'sadocompletev2.7'
        cfg = TaskCatalog(Path('/kata/library')).profile_config(task,'sadocomplete')
        center = np.array([.44638005, -.03894145, -.36153503])
        anchor = dict(target='chasen', side='right', landmark=DEPTH_LANDMARKS['chasen'],
                      frame=cfg['ee_frame'], run_id='test', camera='d435', source='fixed_depth',
                      session_id='s', monotonic_ns=2, sequence=1, xyz_m=center.tolist())
        with TemporaryDirectory() as tmp, patch.object(replay,'step_dir',return_value=Path(tmp)), patch.object(artifacts,'step_dir',return_value=Path(tmp)), patch.object(replay, 'recovery_notice'):
            replay.prepare(dict(mode='live',step=1),cfg)
            data = replay.load(dict(mode='live',inputs={'plan':1}),cfg)
            start = data[1][1600]
            job = SkillJob(dict(step=1,mode='live',run_id='test',inputs=dict(last_motion_receipt=dict(
                frame=1600,sent_ns=1,command=start.tolist())),args=dict(first_frame=1600,last_frame=1840,
                measured_grasp='chasen',ik_grasp='chasen',observe_utensil='chasen')),Mock())
            motion = Mock()
            def approach(job, config, motion, solver, anchor, frame, path, clock, first, indices, target, tolerance, *, reference):
                np.testing.assert_allclose(path[0],start)
                self.assertNotIn("training_reference_sha256",cfg["chasen_dp3"])
                self.assertEqual(cfg["recorded_grasp"]["entry_lift_m"],.020)
                self.assertEqual(len(path) if indices is None else len(indices),168)
                self.assertTrue(np.all(np.diff(clock)>0))
                knots = path if indices is None else path[indices]
                from kata import taught
                from kata.grasp_geometry import grasp_window
                spec = grasp_window(taught.grasp_profile(cfg,'live'),'chasen')
                shift = taught.object_offset(cfg,'chasen',spec,anchor,'test')
                for frame, lift in [(1640,.020),(1674,.020),(1744,.020),(1767,.020)]:
                    expected = data[3][frame,0,:3,3] + shift + [0.,0.,lift]
                    actual = solver.forward(knots[frame-first])[0,:3,3]
                    self.assertLessEqual(np.linalg.norm(actual-expected),.003)
                np.testing.assert_allclose(target,reference[-1,:3,3])
                original = live.training_poses(cfg['chasen_dp3']['guidance_sha256'], (center,np.eye(3),0,None),0)[1]
                np.testing.assert_allclose(target-original[-1,:3,3],[0.,0.,0.],atol=1e-9)
                self.assertFalse(np.allclose(solver.forward(path[-1])[0,:3,3],target))
                self.assertEqual(solver.settings["position_tolerance_m"],.002)
                self.assertEqual(solver.settings["rotation_tolerance_rad"],.035)
                self.assertEqual(tolerance,.015)
                self.target = target
                motion.last_receipt = dict(command=path[-1].tolist(),sent_ns=3)
                return reason
            def closure(label, path, clock, **kwargs):
                np.testing.assert_allclose(path[0],motion.last_receipt['command'])
                self.assertTrue(np.all(np.diff(clock)>0))
                knots = kwargs["preview_indices"]
                end = knots[1793-kwargs["first_frame"]]
                if xy:
                    from kata import taught
                    raw = taught.asset({"reference": cfg["recorded_grasp"]}, "trajectory.npz")
                    np.testing.assert_allclose(clock[:end+1]-clock[0], np.arange(131)/50)
                    np.testing.assert_allclose(path[:end+1,7:19], raw["commands"][330:461,7:19], atol=1e-7)
                    motion.feedback_sample.assert_not_called()
                else:
                    first = np.flatnonzero(np.any(abs(path[:end+1,13:15]-path[0,13:15]) > 1e-8, axis=1))[0]
                    progress = (path[first-1,17]-path[0,17])/(path[end,17]-path[0,17])
                    self.assertAlmostEqual(progress,.5,places=6)
                    self.assertAlmostEqual(clock[first-1]-clock[0],.582,delta=.03)
                    self.assertLess(clock[end]-clock[0],2.55)
                    self.assertGreater(path[end,17],path[first,17])
                    fingers = path[first-1:end+1,13:19]
                    travel = fingers[-1] - fingers[0]
                    moving = np.abs(travel) > 1e-6
                    phase = (fingers[:,moving]-fingers[0,moving])/travel[moving]
                    np.testing.assert_allclose(np.ptp(phase,axis=1),0.,atol=1e-9)
                    self.assertTrue(np.all(phase[-2] < 1.))
                    np.testing.assert_allclose(fingers[-1],data[1][1793,13:19])
                self.assertTrue(np.all(np.diff(knots)>0))
                self.assertEqual(knots[-1],len(path)-1)
                np.testing.assert_allclose(path[end,13:15],data[1][1793,13:15])
                np.testing.assert_allclose(np.ptp(path[:end+1,:7],axis=0),0.,atol=1e-8)
                motion.last_receipt = dict(command=path[-1].tolist(),sent_ns=4)
            motion.segment.side_effect = closure
            with patch.object(live,'initial',return_value=(anchor,(center,np.eye(3),-.09,None))), patch.object(live,'approach',side_effect=approach), patch.object(bowl_placement,'confirm_recorded_palm',return_value={'converged':True,'measured_xyz_m':center-[.067,.043,.09-measured_height]}) as confirm:
                result = replay.replay(job,cfg,None,motion=motion,prepared=data)
                np.testing.assert_allclose(confirm.call_args.args[4][:3,3],self.target)
                self.assertEqual(confirm.call_args.args[5],expected_tolerance)
                self.assertEqual(result['last_frame'],1840)
                motion.segment.assert_called_once()

    def test_stationary_mpa_warns_then_starts_index(self):
        from kata.trajectory import taught_replay as replay
        motion = Mock()
        motion.last_receipt = dict(sent_ns=1)
        q = np.zeros(38)
        q[16] = np.deg2rad(51.)
        motion.feedback_sample.side_effect = [(q,i*20_000_000) for i in range(1,10)]
        rule = dict(minimum_deg=65, stable_s=.1, timeout_s=1.)
        path = np.zeros((10,38))
        path[4:,16] = np.deg2rad(79.)
        with patch("kata.trajectory.kettle_return.monotonic_ns", return_value=200_000_000), self.assertLogs(level="WARNING"):
            angle = replay.chasen_mpa_first(motion,path,np.arange(10)*.02,np.arange(10),0,8,rule)
        self.assertAlmostEqual(angle, 51.)
        self.assertEqual(motion.segment.call_count, 2)
        self.assertGreaterEqual(motion.feedback_sample.call_count, 6)

    def test_stationary_prediction_cannot_hold_arm_off_target(self):
        poses = np.tile(np.eye(4), (8,1,1))
        poses[:,0,3] = np.linspace(0.,.07,8)
        action = np.zeros((16,21))
        action[:,3] = action[:,7] = 1.
        rule = dict(lookahead=4, max_prediction_gap_m=.1, max_prediction_angle_rad=.65,
                    max_step_m=.005, max_rotation_rad=.035)
        current = poses[0].copy()
        for _ in range(14):
            guided, _ = live.guided_action(action, rule, current, poses, np.zeros(3), np.eye(3))
            current = live.waypoint(guided, np.zeros(3), np.eye(3), current, rule)
        np.testing.assert_allclose(current,poses[-1])
        self.assertFalse(action[:,0].any())
