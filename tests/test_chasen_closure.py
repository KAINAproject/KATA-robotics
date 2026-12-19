from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from kata.detection import ObservationUnavailable
from kata.skill_dialog import SkillJob
from kata.tasks import TaskRunner, TaskCatalog, read
from kata.trajectory import chasen_closure as grip

TASK = 'sadocompletev3'
LIBRARY = Path('/kata/library')


class Solver:
    def forward(self, q):
        pose = np.eye(4)
        pose[:3, 3] = q[:3]
        pose[:3, :3] = Rotation.from_rotvec(q[3:6]).as_matrix()
        return np.stack([pose, np.eye(4)])

    def solve(self, goal, reference, seed, hand, **kw):
        row = seed.copy()
        row[:3] = goal[:3, 3]
        row[3:6] = Rotation.from_matrix(goal[:3, :3]).as_rotvec()
        return row, {}


class TestChasenClosure(TestCase):
    def setUp(self):
        self.cfg = TaskCatalog(LIBRARY).profile_config(TASK, 'sadocomplete')
        self.frame = (np.zeros(3), Rotation.from_euler('z', 90, degrees=True).as_matrix(), 0., None)
        self.start = np.zeros(38)
        self.start[2] = .065
        self.start[7] = .06
        self.start[19:] = .05
        self.delta = np.zeros((16, 21))
        self.delta[:, 3] = self.delta[:, 7] = 1.
        self.delta[:, 0] = np.linspace(.0005, .008, 16)
        self.delta[:, 18] = np.linspace(.08, 1.28, 16)

    def test_opt_in_uses_own_task_and_only_ai(self):
        with TemporaryDirectory() as tmp, patch('kata.tasks.Thread'):
            for mode in ['ai', 'ik']:
                runner = TaskRunner(LIBRARY, Path(tmp), 'live', None, planner=True)
                run = runner.start(TASK, 'start', str(uuid4()), action_ids=[11], refinement_mode=mode)
                cfg = read(Path(tmp)/run['run_id']/'profiles/sadocomplete.json')
                self.assertEqual('closure' in cfg.get('chasen_dp3', {}), mode == 'ai')
                self.assertNotIn('closure',runner.catalog.tasks['sadocompletev2.8-xy']['chasen_dp3'])

    def test_origin_rotation_fingers_and_lift(self):
        # Historical run profiles still contain the relative model.
        self.cfg['chasen_dp3']['closure'].pop('output')
        self.cfg['chasen_dp3']['closure'].pop('finger_source')
        q = self.start.copy()
        q[1] += .012
        q[16] = -.02
        self.delta[:, 2] = np.linspace(0, -.01, 16)
        rows, times, xyz = grip.plan(self.cfg, Solver(), self.frame, self.start, q, self.delta)
        np.testing.assert_array_equal(rows[0], self.start)
        self.assertAlmostEqual(xyz[-1, 1], .008)
        self.assertGreaterEqual(xyz[:, 2].min(), .056)
        self.assertLess(xyz[:, 2].min(), .057)
        self.assertAlmostEqual(grip.live.closure_height(self.cfg["chasen_dp3"], "stationary"), .051)
        self.assertAlmostEqual(rows[-1, 16], 1.26)
        self.assertAlmostEqual(rows[-1, 7], .06)
        path = np.tile(self.start, (178, 1))
        path[:, 7:19] = .9
        indices = np.r_[np.arange(0,131,5), np.arange(131,178)]
        cmds, t, ii = grip.join_lift(rows,times,path,np.arange(178)/50,indices,26)
        self.assertTrue(np.all(np.diff(t)>0) and np.all(np.diff(ii)>0))
        self.assertEqual(len(ii),74)
        self.assertEqual(ii[-1],len(cmds)-1)
        np.testing.assert_allclose(cmds[ii[26]],rows[-1])
        np.testing.assert_allclose(cmds[-1, :7],path[-1, :7])
        np.testing.assert_allclose(np.ptp(cmds[ii[26]:,7:19],axis=0),0.)
        np.testing.assert_allclose(cmds[:,19:],.05)

    def test_command_pose_is_composed_once_and_fingers_are_absolute(self):
        self.cfg['chasen_dp3']['closure'].pop('finger_source')
        frame = (np.array([.02, -.03, .0]), *self.frame[1:])
        self.start[:2] = [.08, .05]
        self.start[5] = .25
        measured = self.start.copy()
        measured[0] -= .012
        measured[7:19] = .4
        local = grip.object_pose(Solver().forward(self.start)[0], *frame[:2])
        command = self.delta.copy()
        command[:, :3] += local[:3]
        command[:, 3:9] = local[3:]
        rows, times, xyz = grip.plan(self.cfg, Solver(), frame, self.start, measured, command)
        np.testing.assert_array_equal(rows[0], self.start)
        np.testing.assert_allclose(xyz[-1], self.start[:3] + [0., .008, 0.], atol=1e-9)
        np.testing.assert_allclose(rows[-1, 3:6], self.start[3:6], atol=1e-9)
        np.testing.assert_allclose(rows[1:, 7:19], command[:, 9:])
        self.assertGreaterEqual(times[-1], self.cfg['chasen_dp3']['closure']['duration_s'])

    def test_recorded_fingers_keep_all_teaching_samples_and_arm_waypoints(self):
        self.assertEqual(self.cfg['chasen_dp3']['closure']['finger_source'], 'recorded')
        self.assertEqual(self.cfg['chasen_dp3']['endpoint_left_m'], .010)
        self.assertTrue(self.cfg['recorded_grasp']['recorded_closure_timing'])
        rows = np.tile(self.start, (17, 1))
        rows[:, 0] = np.linspace(0, .007, len(rows))
        rows[1:, 7:19] = -9.  # Must not affect any sent finger angle.
        clock = np.linspace(0, .65, len(rows)) ** 1.1
        path = np.tile(self.start, (178, 1))
        path[:131, 7:19] += np.arange(131)[:, None] * np.linspace(.001, .009, 12)
        path[131:, 7:19] = -8.
        indices = np.r_[np.arange(0, 131, 5), np.arange(131, 178)]
        commands, times, knots = grip.join_lift(rows, clock, path, np.arange(178)/50,
                                                indices, 26, recorded_fingers=True)
        self.assertTrue(np.all(np.diff(times) > 0) and np.all(np.diff(knots) > 0))
        np.testing.assert_allclose(times[knots], indices/50)
        samples = np.searchsorted(times, np.arange(131)/50)
        np.testing.assert_allclose(commands[samples, 7:19], path[:131, 7:19])
        arm = np.searchsorted(times, np.round(clock * (2.6 / clock[-1]), 12))
        np.testing.assert_allclose(commands[arm, :7], rows[:, :7])
        np.testing.assert_array_equal(commands[0], self.start)
        np.testing.assert_allclose(np.ptp(commands[knots[26]:, 7:19], axis=0), 0.)
        np.testing.assert_allclose(commands[-1, 7:19], path[130, 7:19])
        np.testing.assert_allclose(commands[-1, :7], path[-1, :7])

    def test_successful_demonstration_overrides_only_right_fingers(self):
        source = self.cfg['chasen_dp3']['closure']['finger_recording']
        self.assertEqual((source['session'], source['episode']), ('chasenCatchReal', 11))
        fingers = grip.finger_commands(source)
        rows = np.tile(self.start, (17, 1))
        rows[:, 0] = np.linspace(0., .007, 17)
        rows[1:, 7:19] = -9.
        path = np.tile(self.start, (178, 1))
        path[:, 7:19] = -8.
        path[:131, 7:13] = np.load(LIBRARY / 'references/tyasencatch-b13e7c94/trajectory.npz')['commands'][330:461, 7:13]
        path[0, 7:13] = self.start[7:13]
        path[:, 19] += np.linspace(0., .05, 178)
        indices = np.r_[np.arange(0, 131, 5), np.arange(131, 178)]
        args = rows, np.linspace(0., .65, 17)**1.1, path, np.arange(178)/50, indices, 26
        old, t0, i0 = grip.join_lift(*args, recorded_fingers=True)
        commands, times, knots = grip.join_lift(*args, recorded_fingers=True, fingers=fingers)
        np.testing.assert_array_equal(commands[0], self.start)
        np.testing.assert_array_equal(times[knots], t0[i0])
        self.assertTrue(np.all(np.diff(times) > 0))
        samples = np.searchsorted(times, np.round(np.linspace(0., 2.6, 17)[1:], 12))
        np.testing.assert_array_equal(commands[samples, 13:19], fingers[:, 6:])
        np.testing.assert_allclose(commands[np.searchsorted(times, np.arange(131)/50), 7:13], path[:131, 7:13])
        self.assertGreater(np.rad2deg(commands[-1, 7:13]).min(), 40.)
        np.testing.assert_allclose(np.ptp(commands[knots[26]:, 7:19], axis=0), 0.)
        np.testing.assert_allclose(np.rad2deg(commands[-1, [14, 15, 16]]), [95., 5.65, 90.], atol=.01)
        for j in [*range(7), *range(19, 38)]:
            np.testing.assert_allclose(commands[:, j], np.interp(times, t0, old[:, j]))

    def test_mismatched_finger_recording_stops_before_observation(self):
        self.cfg['chasen_dp3']['closure']['finger_recording']['sha256'] = 'wrong'
        job, motion = Mock(), Mock()
        with self.assertRaisesRegex(ValueError, 'checksum'):
            grip.play(job, self.cfg, motion, Solver(), {}, self.frame, {}, 1767, 26, None, None, None)
        job.ask.assert_not_called()
        motion.segment.assert_not_called()

    def test_causal_state_excludes_newer_and_stale_feedback(self):
        for offset in (1, -50_000_001):
            job = SkillJob({}, Mock(return_value=dict(history=[], stamp=100_000_000+offset,
                                                     joints=self.start.tolist())))
            with self.assertRaises(ObservationUnavailable):
                grip.live.measured_at(job, 100_000_000, causal=True)

    def test_position_priority_retry_keeps_tolerances_and_propagates_failure(self):
        solver = Solver()
        solver.solve = Mock(side_effect=grip.IKError('unreachable'))
        with self.assertRaises(grip.IKError):
            grip.plan(self.cfg, solver, self.frame, self.start, self.start, self.delta)
        first, retry = solver.solve.call_args_list
        np.testing.assert_array_equal(first.args[0], retry.args[0])
        self.assertEqual(first.kwargs['position_tolerance_m'], retry.kwargs['position_tolerance_m'])
        self.assertEqual(retry.kwargs['rotation_weight'], .005)

    def test_left_move_does_not_require_another_position_check(self):
        source = self.cfg['chasen_dp3']['closure']['finger_recording']
        self.assertEqual(source['episode'], 11)
        u, v = np.array(source['measured_start_rotation_6d']).reshape(2, 3)
        target = self.frame[1] @ np.column_stack((u, v, np.cross(u, v)))
        initial = Rotation.from_matrix(target) * Rotation.from_euler('x', 13, degrees=True)
        self.start[3:6] = initial.as_rotvec()
        motion = Mock(last_receipt={'command': self.start.tolist()})
        check = grip.move_before_close(self.cfg, motion, Solver(), self.frame,
                                       dict(observed_ns=4, target_xyz_m=self.start[:3], position_tolerance_m=.010))
        motion.segment.assert_called_once()
        rows = motion.segment.call_args.args[1]
        np.testing.assert_allclose(Solver().forward(rows[-1])[0, :3, :3], target, atol=1e-6)
        self.assertEqual(check['left_shift_m'], 0.)
        np.testing.assert_allclose(rows[:, :3], np.tile(self.start[:3], (len(rows), 1)))
        self.assertAlmostEqual(check['left_duration_s'], 2.)
        motion.job.ask.assert_not_called()

    def test_approved_whisk_uses_only_fingers(self):
        from kata.trajectory import taught_replay
        cloud = np.zeros((1024, 3))
        motion = Mock(last_receipt=dict(sent_ns=4, command=self.start.tolist()))
        stamp = monotonic_ns()
        check = dict(observed_ns=4, target_xyz_m=self.start[:3]+.02, measured_xyz_m=self.start[:3],
                     position_tolerance_m=.01, qwen_approved=True)
        recorded = np.tile(self.start, (27, 1))
        recorded[:, 0] += np.linspace(0., .012, len(recorded))
        job = SkillJob(dict(mode="live"), Mock(side_effect=[
            dict(monotonic_ns=stamp, session_id="same"),
            dict(history=[(stamp-1, self.start)], stamp=stamp+1, joints=self.start)]))
        with patch.object(grip.live, "points", return_value=cloud), \
             patch.object(grip, "observe", return_value=(cloud, None, (512,512))), \
             patch.object(taught_replay, "held_after_review", return_value=(self.start,stamp+2)):
            grip.play(job, self.cfg, motion, Solver(), dict(session_id="same"), (*self.frame[:3],cloud),
                      check, 1767, 26, recorded, np.arange(27)/50, None)
        rows = motion.segment.call_args.args[1]
        np.testing.assert_allclose(np.ptp(rows[:,:7],axis=0), 0.)
        self.assertGreater(np.ptp(rows[:,16]), .5)
        self.assertEqual(job.ask.call_count, 2)

    def test_low_feedback_at_handoff_keeps_the_command_floor(self):
        measured = self.start.copy()
        measured[2] = .054
        check = dict(observed_ns=4, target_xyz_m=self.start[:3], position_tolerance_m=.015, stationary_handoff=True)
        cloud = np.zeros((1024, 3))
        frame = (*self.frame[:3], cloud)
        motion = Mock(last_receipt={'sent_ns':4, 'command':self.start.tolist()})
        stamp = monotonic_ns()
        command = self.delta.copy()
        command[:, 2:9] = grip.object_pose(Solver().forward(self.start)[0], *frame[:2])[2:]
        recorded = np.tile(self.start, (27, 1))
        recorded[:, 16] = np.linspace(0., 1.13, len(recorded))
        ask = Mock(side_effect=[
            dict(monotonic_ns=stamp, session_id='same'),
            dict(history=[(stamp-5_000_000, measured)], stamp=stamp+1, joints=self.start),
            dict(sha256=self.cfg['chasen_dp3']['closure']['sha256'], closure_command=command,
                 clipped_values=0, raw_fingers_rad=command[:,9:].tolist())])
        job = SkillJob(dict(mode='live', step=1, run_id='test'), ask)
        with TemporaryDirectory() as tmp, patch.object(grip.live, 'points', return_value=cloud), \
                patch.object(grip, 'observe', return_value=(cloud, None, (512, 512))), \
                patch.object(grip, 'log_recognition'):
            job.artifact_directory = Path(tmp)
            (Path(tmp)/'step-1').mkdir()
            grip.play(job, self.cfg, motion, Solver(), {'session_id':'same'}, frame,
                      check, 1767, 26, recorded, np.arange(27)/50, None)
            notice = read(Path(tmp)/"recovery-notices.json")[-1]
            self.assertIn("警告：茶筅", notice["message"])
            with np.load(Path(tmp)/'step-1/chasen-closure-input.npz') as d:
                np.testing.assert_allclose(d['state'][9:], measured[:19])
                self.assertAlmostEqual(d['state'][2], .054)
                self.assertAlmostEqual(d['base_command'][2], .065)
                self.assertEqual(d['measured_ns'], stamp-5_000_000)
                np.testing.assert_allclose(ask.call_args.kwargs['measured_state'], d['state'])
                np.testing.assert_allclose(ask.call_args.kwargs['base_pose'], d['base_command'][:9])
            trace = read(Path(tmp)/'step-1/chasen-closure.json')
            self.assertEqual(trace['finger_source'], 'recorded')
            self.assertEqual((trace['finger_recording'], trace['finger_episode']), ('chasenCatchReal', 11))
            self.assertEqual(trace['finger_recording_sha256'],
                             self.cfg['chasen_dp3']['closure']['finger_recording']['sha256'])
            np.testing.assert_allclose(trace['commands'], motion.segment.call_args.args[1])
            np.testing.assert_allclose(trace['times'], motion.segment.call_args.args[2])
        self.assertAlmostEqual(check['closure_dp3']['measured_height_m'], .054)
        motion.segment.assert_called_once()
        label, rows, _ = motion.segment.call_args.args
        self.assertEqual(label, 'chasen_dp3')
        self.assertGreaterEqual(rows[:, 2].min(), .056)
        self.assertAlmostEqual(rows[-1, 16], np.pi/2, places=5)

    def test_invalid_action_and_old_observation_do_not_move(self):
        for invalid in [self.delta[:15],np.zeros_like(self.delta),self.delta*np.nan]:
            with self.assertRaises(ObservationUnavailable):
                grip.plan(self.cfg,Solver(),self.frame,self.start,self.start,invalid)
        motion = Mock(last_receipt={'sent_ns':4})
        for stamp,session in [(3,'same'),(monotonic_ns()-900000000,'same'),(monotonic_ns(),'other')]:
            job = SkillJob({},Mock(return_value={'monotonic_ns':stamp,'session_id':session}))
            with self.assertRaises(ObservationUnavailable):
                grip.play(job,self.cfg,motion,Solver(),{'session_id':'same'},self.frame,
                          {'observed_ns':4},1767,26,None,None,None)
            motion.segment.assert_not_called()
