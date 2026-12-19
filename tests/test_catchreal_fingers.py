"""CatchReal grasp and carry handoffs with robot I/O disabled."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from kata import taught
from kata.grasp_geometry import grasp_window
from kata.skill_dialog import SkillJob
from kata.tasks import TaskCatalog, apply_approach_modes
from kata.trajectory import bowl_placement, catchreal_fingers, chasen_live, kettle_carry, taught_replay

TASK = 'sadocompletev3'
CASES = {
    'kettle': (330, 530, 33, dict(measured_grasp='kettle', ik_grasp='kettle', observe_kettle='kettle')),
    'chakin': (1330, 1460, 34, dict(ik_grasp='chakin', observe_utensil='chakin')),
    'caddy': (2120, 2281, 25, {}),
}


class CatchRealFingersTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = TaskCatalog(Path('/kata/library'))
        cls.config = cls.catalog.profile_config(TASK, 'sadocomplete')
        with TemporaryDirectory() as tmp, patch.object(taught_replay, 'step_dir', return_value=Path(tmp)):
            taught_replay.prepare(dict(mode='live', step=1), cls.config)
            cls.data = taught_replay.load(dict(mode='live', inputs={'plan': 1}), cls.config)

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.step = self.root / 'step-1'
        self.step.mkdir()

    def job(self, first, last, receipt, **kwargs):
        job = SkillJob(dict(step=1, run_id='test', mode='live', args=dict(first_frame=first, last_frame=last, **kwargs),
                            inputs=dict(last_motion_receipt=receipt)), Mock())
        job.artifact_directory = self.root
        return job

    def pickup(self, name, cfg, *, approved=False):
        first, last, _, args = CASES[name]
        receipt = dict(frame=first, sent_ns=1, command=self.data[1][first].tolist())
        job = self.job(first, last, receipt, **args)
        target, side, landmark = taught.tool_identity(name)
        xyz = (taught.caddy_reference(cfg)['lid_xyz_m'] if name == 'caddy' else
               grasp_window(taught.grasp_profile(cfg, 'live'), name)['reference_object_xyz_m'])
        anchor = dict(target=target, side=side, landmark=landmark, frame=cfg['ee_frame'], run_id='test',
                      camera='d435', source='fixed_depth', session_id='s', monotonic_ns=2, sequence=1, xyz_m=xyz)
        if name == 'caddy':
            anchor['quality'] = dict(tray_center_xyz_m=[xyz[0]-.10, xyz[1]-.065, xyz[2]-.05])
        frame = (np.asarray(xyz), np.eye(3), (-.034, None), None)
        motion = Mock()
        if approved:
            motion.hold_grip_ns = 5

        def reach(*a, **kw):
            self.assertEqual(kw['name'], name)
            self.handoff = a[6][-1].copy()
            self.reach_path, self.reach_time = a[6:8]
            source = cfg[name + '_dp3'].get('finger_recording', {})
            if 'approach_sha256' in source:
                path, clock = a[6:8]
                np.testing.assert_allclose(path[0, :7], receipt['command'][:7], atol=1e-6)
                poses = np.stack([a[3].forward(q)[0] for q in path])
                travel = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
                self.assertTrue(np.all(np.diff(clock) > 0))
                self.assertLessEqual(np.max(travel / np.diff(clock)), .100001)
                self.assertLessEqual(np.max(abs(np.diff(path[:, :7], axis=0)) / np.diff(clock)[:, None]), .450001)
                asset = Path('/kata/library/references') / f"{source['session']}-{source['episode']}-approach.json"
                demo = json.loads(asset.read_bytes())
                guide = kw['reference'][:, :3, 3]
                entry = demo['times'].index(demo['entry_s'])
                np.testing.assert_allclose(guide[0], frame[0] + demo['xyz'][entry])
                np.testing.assert_allclose(guide[-1], a[10])
                np.testing.assert_allclose(poses[-1, :3, 3], a[10], atol=.0005)
                ticks = np.linspace(0., demo['times'][-1], len(path))
                stop = kw['entry_stop']
                self.assertLess(stop, len(path))
                self.assertLessEqual(ticks[stop-1], demo['entry_s'] + .5)
                self.assertGreater(ticks[stop], demo['entry_s'] + .5)
                k = np.searchsorted(ticks, demo['entry_s'])
                expected = [np.interp(ticks[k], demo['times'][entry:], col) for col in guide.T]
                np.testing.assert_allclose(poses[k, :3, 3], expected, atol=.0005)
                self.assertLess(np.linalg.norm(poses[k, :3, :3] - demo['rotation'][entry]), .06)
            if 'pinch_start_m' in a[1].get(name + '_dp3', {}):
                goal = kw['reference'][0].copy()
                mean = [-.04748, -.03688, .09058] if name == 'chakin' else [-.04681, -.03585, .05106]
                goal[:3, 3] = frame[0] + mean + a[1][name + '_dp3']['pinch_start_m']
                self.handoff, _ = a[3].solve(goal, self.handoff, self.handoff, 0)
            motion.last_receipt = dict(command=self.handoff.tolist(), sent_ns=3)

        def segment(label, rows, clock, **kw):
            motion.last_receipt = dict(command=rows[-1].tolist(), sent_ns=6)

        motion.segment.side_effect = segment
        with (patch.object(chasen_live, 'initial', return_value=(anchor, frame)),
              patch.object(chasen_live, 'approach', side_effect=reach) as approach,
              patch.object(taught_replay, 'wait_for_grasp', side_effect=lambda *a, **kw: (self.handoff, 5)),
              patch('kata.trajectory.cup_fingers.wait_for_thumb'),
              patch.object(bowl_placement, 'confirm_recorded_palm', side_effect=lambda *a, **kw:
                           dict(measured_xyz_m=a[4][:3, 3].tolist(), converged=True, warning=approved))):
            result = taught_replay.replay(job, cfg, None, motion=motion, prepared=self.data)
        approach.assert_called_once()
        self.assertEqual(result['last_frame'], last)
        return motion.segment.call_args, result['outputs']['last_motion_receipt']

    def test_v31_preflight_caddy_carry_through_release(self):
        from threading import Event
        from kata.trajectory.preflight import ModelMotion

        cfg = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        _, receipt = self.pickup('caddy', cfg)
        job = self.job(2281, 2420, receipt)
        job["inputs"]["caddy_lift_offset_m"] = [0., 0., 0.]
        job['inputs']['fixed_caddy'] = dict(xyz_m=[.423, .038, -.374],
            quality=dict(tray_center_xyz_m=[.311, -.027, -.43]))
        motion = ModelMotion(cfg, Event(), np.asarray(receipt['command']))
        motion.row = dict(first_frame=2281, issues=[], pending=[])
        with patch.object(motion, "segment", wraps=motion.segment) as segments:
            result = taught_replay.replay(job, cfg, None, motion=motion, prepared=self.data)
        for segment in segments.call_args_list[:2]:
            label, rows, clock = segment.args
            self.assertIn(label, ("taught_reference", "caddy_lower"))
            self.assertLessEqual(rows[1:, 3].max(), 0.)
            self.assertLessEqual(np.max(abs(np.diff(rows[:, :7], axis=0)) / np.diff(clock)[:, None]), .450001)
        self.assertEqual(result['last_frame'], 2420)
        self.assertAlmostEqual(result['caddy_lateral_shift_m'], -.065)
        self.assertFalse(motion.row['issues'])

    def test_caddy_uses_tray_centerline_only_in_live_v31(self):
        cfg = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        shot = dict(xyz_m=[.423, .038, -.374], quality=dict(tray_center_xyz_m=[.311, -.027, -.43]))
        self.assertAlmostEqual(taught_replay.caddy_shift(cfg, shot, 'live'), -.065)
        self.assertAlmostEqual(taught_replay.caddy_shift(self.config, shot, 'live'), .012)
        shot.pop('quality')
        with self.assertRaises(taught_replay.ObservationUnavailable):
            taught_replay.caddy_shift(cfg, shot, 'live')

    def test_v31_uses_v3_chakin_and_caddy_recordings(self):
        cfg = self.catalog.profile_config('sadocompletev3.1', 'sadocomplete')
        for name in ('chakin', 'caddy'):
            with self.subTest(name=name):
                call, _ = self.pickup(name, cfg)
                _, rows, times = call.args
                info = json.loads((self.step / f'{name}-closure.json').read_bytes())
                if name == 'chakin':
                    old = deepcopy(self.config['chakin_dp3'])
                    old.pop('guidance_sha256')
                    old.update(epoch=25, table_xy='ee_xyz', checkpoint='chakin-dp3-ee-f5ccca022fc8.pt',
                               sha256='f5ccca022fc8a4791463598751c931bfbd3dcbe5cfae77c4c01528af3b2d33c7')
                    old['finger_recording']['approach_sha256'] = 'f270a102885fed9608e395cf621025200be65d39ea9b510dd6aeb7075373d4a0'
                    self.assertEqual(cfg['chakin_dp3'], dict(old, stationary_handoff=True,
                        measured_height_allowance_m=.002, pinch_height_allowance_m=.0005,
                        stationary_closure=dict(settled_seconds=.3, settled_spread_m=.0015, settled_radius_m=.025)))
                    recorded = catchreal_fingers.finger_commands(cfg['chakin_dp3']['finger_recording'], name)
                    np.testing.assert_array_equal(np.asarray(info['commands'])[1:, 10], recorded[:, 10])
                    idx = np.searchsorted((times-times[0]).round(10), np.round(info['times'][1:], 10))
                    np.testing.assert_array_equal(rows[idx, 17], recorded[:, 10])
                    self.assertLessEqual(np.max(abs(np.diff(rows[:, 17])) / np.diff(times)), 5.00001)
                    self.assertNotIn('wrist_sha256', info)
                    self.assertEqual(info['finger_episode'], 34)
                else:
                    self.assertEqual(cfg['caddy_dp3'], dict(self.config['caddy_dp3'], entry_hand_points=64, entry_consecutive_frames=2))
                    self.assertNotIn('wrist_sha256', info)
                    self.assertEqual(info['finger_episode'], 25)
                self.assertTrue(np.all(np.diff(times) > 0))
                np.testing.assert_allclose(rows[0, :7], self.handoff[:7])
                if name == 'caddy':
                    self.assertEqual(len(call.kwargs['caddy_guard']['targets_xyz_m']), len(rows))

    def test_chakin_checks_reach_before_handoff(self):
        cfg = deepcopy(self.catalog.profile_config("sadocompletev3.1", "sadocomplete"))
        with patch.object(chasen_live, "ee_height", return_value=.084), self.assertRaisesRegex(
                taught_replay.GraspNotConverged, "茶巾への接近"):
            self.pickup("chakin", cfg)
        self.assertFalse(hasattr(self, "handoff"))
        cfg["chakin_dp3"]["finger_recording"]["approach_sha256"] = "invalid"
        with self.assertRaisesRegex(ValueError, "checksum"):
            catchreal_fingers.validate(cfg)

    def test_chakin_rejects_low_mid_closure_without_wrist_recording(self):
        from kata.detection import GraspNotConverged
        rule = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")["chakin_dp3"]
        frame = (np.zeros(3), np.eye(3), (0., None), None)
        path = np.zeros((3, 38))
        path[:, 0] = [.090, .084, .090]
        solver = Mock()
        solver.forward.side_effect = lambda q: np.array([np.eye(4) + np.eye(4, k=1) * q[0]])
        def replay(hold):
            return catchreal_fingers.replay({}, "chakin", rule["finger_recording"], path[0], path,
                                            np.array([0., .5, 1.]), None, 2, solver=solver, frame=frame,
                                            minimum=rule["min_ee_height_m"] - rule["pinch_height_allowance_m"], hold_arm=hold)

        for reason in ("normal", "stationary"):
            self.assertAlmostEqual(chasen_live.closure_height(rule, reason), .083)
        self.assertEqual(rule["min_ee_height_m"], .085)
        for hold in (False, True):
            for height in (.084, .08449):
                path[1, 0] = height
                with self.subTest(hold=hold, height=height), self.assertRaisesRegex(GraspNotConverged, "握り込み"):
                    replay(hold)
            with patch.object(catchreal_fingers, "step_dir", return_value=self.step), patch.object(catchreal_fingers, "log_recognition"):
                for height in (.0845, .0848, .085, .086):
                    path[1, 0] = height
                    replay(hold)

    def test_low_planned_cloth_grip_holds_arm_without_visual_review(self):
        cfg = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        original = catchreal_fingers.replay
        def low(*args, **kwargs):
            if not kwargs["hold_arm"]:
                raise catchreal_fingers.ClothClosureTooLow("84.4 mm")
            return original(*args, **kwargs)
        with patch.object(catchreal_fingers, "replay", side_effect=low) as replay, \
                patch.object(taught_replay, "visual_decision") as review:
            call, _ = self.pickup("chakin", cfg)
            self.assertEqual([c.kwargs["hold_arm"] for c in replay.call_args_list], [False, True])
            review.assert_not_called()
            info = json.loads((self.step/"chakin-held-grip.json").read_text())
            end = call.kwargs["preview_indices"][info["held_through_frame"] - call.kwargs["first_frame"]]
            rows = call.args[1][:end+1]
            np.testing.assert_allclose(rows[:,:7], np.tile(self.handoff[:7], (len(rows),1)))
            self.assertGreater(np.ptp(rows[:,7:19],axis=0).max(), .1)

    def test_low_stationary_cloth_uses_only_fingers(self):
        cfg = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        height = chasen_live.ee_height
        def low_after_approach(xyz, frame):
            return .0794 if hasattr(self, "handoff") else height(xyz, frame)
        with patch.object(chasen_live, "ee_height", side_effect=low_after_approach), \
                patch.object(chasen_live, "stationary_feedback", side_effect=lambda *a: (self.handoff, 6)) as still, \
                self.assertLogs(level="WARNING") as logs:
            call, _ = self.pickup("chakin", cfg)
        still.assert_called_once()
        self.assertIn("79.4 mm", logs.output[-1])
        spec = grasp_window(taught.grasp_profile(cfg, "live"), "chakin")
        end = call.kwargs["preview_indices"][spec["recorded_until_frame"] - call.kwargs["first_frame"]]
        rows = call.args[1][:end+1]
        self.assertTrue(np.all(rows[:, :7] == self.handoff[:7]))
        self.assertGreater(np.ptp(rows[:, 7:19], axis=0).max(), .1)

    def test_low_held_cloth_grip_still_stops(self):
        cfg = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        with patch.object(catchreal_fingers, "replay", side_effect=catchreal_fingers.ClothClosureTooLow("low")) as replay, \
                patch.object(taught_replay, "visual_decision") as review:
            with self.assertRaises(catchreal_fingers.ClothClosureTooLow):
                self.pickup("chakin", cfg)
            self.assertEqual([c.kwargs["hold_arm"] for c in replay.call_args_list], [False, True])
            review.assert_not_called()

    def test_chakin_pips_curled_before_pinch(self):
        cfg = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        call, _ = self.pickup("chakin", cfg)
        cols = [12, 10, 7]
        path = self.reach_path[:, cols]
        dt = np.diff(self.reach_time)
        self.assertLessEqual(np.max(abs(np.diff(path, axis=0)) / dt[:, None]), 5.)
        self.assertTrue(np.all(np.diff(path, axis=0) >= -1e-9))
        held = path[self.reach_time - self.reach_time[0] >= .6]
        self.assertGreater(len(held), 0)
        for rows in (held, call.args[1][:, cols]):
            np.testing.assert_allclose(np.degrees(rows), np.tile([94.88, 95., 99.07], (len(rows), 1)), atol=.01)

    def test_offset_warning_holds_the_accepted_arm(self):
        cfg = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        for name in CASES:
            with self.subTest(name=name):
                call, _ = self.pickup(name, cfg, approved=True)
                _, rows, clock = call.args
                arm = slice(19,26) if name == "kettle" else slice(0,7)
                info = json.loads((self.step/f"{name}-closure.json").read_bytes())
                closed = clock-clock[0] <= info["duration_s"]+1e-9
                np.testing.assert_allclose(rows[closed,arm], np.tile(self.handoff[arm], (sum(closed),1)))
                self.assertNotIn("wrist_sha256", info)

    def test_each_live_grasp_changes_only_its_fingers(self):
        for name, (_, _, episode, _) in CASES.items():
            with self.subTest(target=name):
                old = deepcopy(self.config)
                source = old[name + '_dp3'].pop('finger_recording')
                previous, _ = self.pickup(name, old)
                current, receipt = self.pickup(name, self.config)
                _, baseline, before = previous.args
                _, rows, times = current.args
                session, joints = catchreal_fingers.SOURCES[name]
                info = json.loads((self.step / f'{name}-closure.json').read_bytes())
                self.assertEqual((session, episode), (info['finger_recording'], info['finger_episode']))
                self.assertEqual(info['finger_recording_sha256'], source['sha256'])
                np.testing.assert_array_equal(rows[0, joints], self.handoff[joints])
                self.assertAlmostEqual(times[-1], before[-1])
                self.assertTrue(np.all(np.diff(times) > 0))
                self.assertLessEqual(np.max(abs(np.diff(rows[:, joints], axis=0)) / np.diff(times)[:, None]), 5.00001)
                expected = catchreal_fingers.finger_commands(source, name)
                if name == 'chakin':
                    raw = json.loads(Path('/kata/library/references/ChakinCatchReal-34-fingers.json').read_text())
                    recorded = np.asarray(raw['commands'])
                    np.testing.assert_array_equal(expected[:, 6:], recorded[:, 6:])
                    np.testing.assert_array_equal(expected[0, :6], recorded[0, :6])
                    self.assertTrue(np.all(np.diff(expected[:, :6], axis=0) >= 0))
                    np.testing.assert_array_equal(expected[-1, :6], recorded[:, :6].max(axis=0))
                    self.assertEqual(self.config['chakin_dp3']['stationary_closure']['settled_radius_m'], .025)
                idx = np.searchsorted((times-times[0]).round(10), np.round(info['times'][1:], 10))
                np.testing.assert_array_equal(rows[idx, joints], expected)
                np.testing.assert_array_equal(np.asarray(receipt['command'])[joints], expected[-1])
                self.assertFalse(np.allclose(baseline[-1, joints], expected[-1]))
                np.testing.assert_allclose(np.ptp(rows[idx[-1]:, joints], axis=0), 0.)
                for j in np.delete(np.arange(38), joints):
                    np.testing.assert_allclose(rows[:, j], np.interp(times, before, baseline[:, j]), atol=1e-9)
                knots = previous.kwargs.get('preview_indices')
                np.testing.assert_allclose(times[current.kwargs['preview_indices']], before if knots is None else before[knots])
                if name == 'caddy':
                    guard = current.kwargs['caddy_guard']
                    self.assertEqual(len(guard['targets_xyz_m']), len(rows))
                    self.assertEqual(guard['tracking_point'], 'ee')
                    old_xyz = np.asarray(previous.kwargs['caddy_guard']['targets_xyz_m'])
                    expected_xyz = np.column_stack([np.interp(times, before, col) for col in old_xyz.T])
                    np.testing.assert_allclose(guard['targets_xyz_m'], expected_xyz, atol=1e-9)

    def test_ik_and_previous_profiles_keep_their_recordings(self):
        cfg = deepcopy(self.config)
        task = dict(self.catalog.tasks[TASK], refinement_mode='ik', action_refinement_modes={})
        apply_approach_modes(cfg, task)
        for name in CASES:
            self.assertNotIn(name + '_dp3', cfg)
            previous = self.catalog.profile_config('sadocompletev2.8-xy', 'sadocomplete')
            self.assertNotIn('finger_recording', previous[name + '_dp3'])

    def test_wrong_hand_or_changed_recording_is_rejected(self):
        rule = self.config['kettle_dp3']['finger_recording']
        with self.assertRaises(ValueError):
            catchreal_fingers.finger_commands(rule, 'caddy')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            catchreal_fingers.finger_commands(dict(rule, sha256='invalid'), 'kettle')

    def test_kettle_grip_survives_pour_until_seated_then_rejoins_open_hand(self):
        _, receipt = self.pickup('kettle', self.config)
        held = np.asarray(receipt['command'])[26:]
        motion = Mock(last_receipt=receipt)

        def play(label, rows, times, **kw):
            np.testing.assert_allclose(rows[0], motion.last_receipt['command'], atol=1e-9)
            if label == 'taught_reference':
                self.assertEqual(kw['first_frame'], 708)
                np.testing.assert_array_equal(rows[0, 26:], held)
                opened = kw['preview_indices'][772-708]
                np.testing.assert_allclose(rows[opened, 26:], self.data[1][772, 26:])
            else:
                np.testing.assert_allclose(np.max(abs(rows[:, 26:]-held)), 0.)
            motion.last_receipt = dict(command=rows[-1].tolist(), sent_ns=motion.last_receipt['sent_ns']+1)

        motion.segment.side_effect = play

        def height(motion, config, solver, **kw):
            return float(solver.forward(np.array(motion.last_receipt['command']))[1, 2, 3]), 7

        with (patch.object(kettle_carry, 'height_sample', side_effect=height),
              patch('kata.trajectory.kettle_return.fresh_feedback', return_value=iter([(np.asarray(receipt['command']), 7)])),
              patch.object(kettle_carry, 'measured_placement', return_value=dict(ready=True, error=0.)) as seat):
            lift = taught_replay.replay(self.job(530, 630, receipt), self.config, None, motion=motion, prepared=self.data)
            job = self.job(630, 780, lift['outputs']['last_motion_receipt'])
            job['inputs']['kettle_carry_height'] = lift['outputs']['kettle_carry_height']
            result = taught_replay.replay(job, self.config, None, motion=motion, prepared=self.data)
            seat.assert_called_once()
        np.testing.assert_allclose(result['outputs']['last_motion_receipt']['command'][26:], self.data[1][780, 26:])

    def test_large_handoff_and_repeated_targets_keep_the_clock_monotonic(self):
        q = np.zeros((17, 12))
        q[1] = 1.
        clock = catchreal_fingers._finger_clock(q, .1)
        self.assertTrue(np.all(np.diff(clock) > 0))
        self.assertLessEqual(np.max(abs(np.diff(q, axis=0)) / np.diff(clock)[:, None]), 5.00001)
