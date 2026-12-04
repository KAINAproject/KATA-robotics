from concurrent.futures import Future
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from policies.reference_replay.pick_place_hybrid import load_reference, plan
from policies.reference_replay.planner import load_config
from policies.reference_replay.pick_place_phases import Phase
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.reference_replay import visual_servo_dp

CONFIG = Path('/kata/library/profiles/sadocupyakan-v2.json')


class SadoCupYakanV2AnchorReplayTest(unittest.TestCase):
    def test_cup_observation_follows_the_kettle_reference_and_only_cup_phases_are_refined(self):
        config = load_config(CONFIG)
        reference = load_reference(config)
        self.assertEqual(len(reference.joints), 540)
        self.assertEqual([(p.side, p.stage, p.commit) for p in reference.phases],
                         [('right', 'pick', 48), ('right', 'place', 120),
                          ('left', 'pick', 373), ('left', 'place', 509)])
        self.assertEqual(config['refinement']['pick_handoff_distance_m'], .10)
        self.assertEqual(config['refinement']['grasp_position_tolerance_m'], .005)
        self.assertEqual(config['refinement']['update_hz'], 5)
        self.assertEqual(config['refinement']['prediction_stop'], {'translation_m': .005, 'rotation_deg': .5})
        checkpoint = Path(config['refinement']['checkpoint']) / 'refinement.json'
        self.assertIs(json.loads(checkpoint.read_text())['finger_input'], False)

    def test_plan_preserves_kettle_trajectory_under_cup_anchor_changes(self):
        config = load_config(CONFIG)
        reference = load_reference(config)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'plan'
            report = plan(config, reference, None, output, {'kind': 'bundled_smoke'})
            self.assertEqual(report['cup_handover_refresh_frame'], 328)
            self.assertEqual(report['kettle_reference_frames'], [144, 325])
            self.assertFalse(report['robot_commands_sent'])
            with np.load(output / 'trajectory.npz', allow_pickle=False) as frames:
                commands = frames['commands']
                np.testing.assert_array_equal(commands[144:329], reference.joints[144:329])
                self.assertGreater(np.max(np.abs(commands[:129, :7] - reference.joints[:129, :7])), 0.001)
                self.assertGreater(np.max(np.abs(commands[329:, 19:26] - reference.joints[329:, 19:26])), 0.001)
                np.testing.assert_array_equal(commands[:, 7:19], reference.joints[:, 7:19])
                np.testing.assert_array_equal(commands[:, 26:38], reference.joints[:, 26:38])

    def test_prediction_stop_requires_both_strict_raw_output_norm_limits(self):
        limits = {'translation_m': .005, 'rotation_deg': .5}
        stop = visual_servo_dp.prediction_converged
        self.assertTrue(stop(.0049, np.deg2rad(.49), limits))
        self.assertFalse(stop(.005, 0., limits))
        self.assertFalse(stop(0., np.deg2rad(.5), limits))
        self.assertFalse(stop(.004, np.deg2rad(.7), limits))
        self.assertFalse(stop(.006, np.deg2rad(.1), limits))
        self.assertFalse(stop(None, None, limits))

    def test_stall_requires_an_unreached_command_and_little_measured_motion(self):
        stall = visual_servo_dp.PalmStall(.4, .002, .005)
        origin = np.zeros(3)
        target = np.array([.01, 0., 0.])
        self.assertFalse(stall.observe(origin, target, 0.))
        self.assertFalse(stall.observe(np.array([.003, 0., 0.]), target, .39))
        self.assertFalse(stall.observe(np.array([.003, 0., 0.]), target, .65))
        self.assertTrue(stall.observe(np.array([.003, 0., 0.]), target, .8))
        self.assertFalse(stall.observe(target, target, .81))
        self.assertFalse(stall.observe(origin, target, .82))

    def test_lift_moves_one_palm_up_in_root_coordinates(self):
        config = load_config(CONFIG)
        reference = load_reference(config)
        q = reference.joints[373]
        solver = TablePinocchioIK(np.eye(4), config['ik'])
        measured = solver.forward(q)[1]
        joints, times, goal = visual_servo_dp.stall_lift_trajectory(solver, q, measured, q, 1, .02, .4)
        np.testing.assert_array_equal(joints[0], q)
        np.testing.assert_array_equal(joints[:, :19], np.repeat(q[None, :19], len(joints), axis=0))
        np.testing.assert_array_equal(joints[:, 26:], np.repeat(q[None, 26:], len(joints), axis=0))
        np.testing.assert_allclose(goal[:3, 3] - measured[:3, 3], [0., 0., .02])
        np.testing.assert_array_equal(goal[:3, :3], measured[:3, :3])
        self.assertLessEqual(np.linalg.norm(solver.forward(joints[-1])[1, :3, 3] - goal[:3, 3]), .002)
        self.assertEqual(times[-1], .4)

    def test_visual_servo_lifts_once_then_observes_the_raised_hand(self):
        config = load_config(CONFIG)
        phase = Phase('right', 'pick', 0, 10, 13, 18)
        commands = np.zeros((28, 38))
        poses = np.broadcast_to(np.eye(4), (28, 2, 4, 4)).copy()
        now = 2.
        measured = np.zeros(38)
        recovered = False
        phases = []
        logs = []
        post_lift_waits = []
        small_prediction_times = []

        class CartesianSolver:
            def forward(self, joints):
                palm = np.stack((np.eye(4), np.eye(4)))
                palm[0, :3, 3] = joints[:3]
                return palm

            def solve(self, pose, recorded, seed, hand):
                q = seed.copy()
                q[:3] = pose[:3, 3]
                return q, {'position_error_m': 0.}

        class ImmediateWorker:
            def __init__(self, max_workers):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                pass

            def submit(self, f, *args, **kwargs):
                result = Future()
                result.set_result(f(*args, **kwargs))
                return result

        def history(after, stop, *, timeout):
            if recovered:
                post_lift_waits.append(timeout)
            capture = SimpleNamespace(sequence=1, monotonic_ns=after, timestamp_ns=after)
            sample = SimpleNamespace(cameras=[capture] * 3, monotonic_ns=after, joint_monotonic_ns=after)
            return [sample, sample]

        model = CartesianSolver()

        def infer(side, history, solver):
            palm = solver.forward(measured)
            # Reach the commanded position after lift, but retain a large model rotation until
            # the post-approach loop has consumed at least one prediction.
            tracked = any(row.get('tracking_grasp') for row in logs)
            rotation = np.deg2rad(.25 if tracked else .8)
            action = np.array([.001 if recovered else .06, 0., 0., 0., 0., rotation])
            if tracked:
                small_prediction_times.append(history[-1].monotonic_ns)
            return action, dict(status='visual_target', inference_ms=5.), palm

        client = SimpleNamespace(observations=SimpleNamespace(history=history), infer_history=infer)

        def send(command, phase_name, timestamp):
            nonlocal now, measured, recovered
            now = max(now, timestamp)
            if phase_name.endswith('_stall_lift'):
                recovered = True
            if recovered:
                measured = command.copy()

        def segment(send, phase_name, trajectory, times, settings):
            phases.append(phase_name)
            send(trajectory[-1], phase_name, now + (times[-1] - times[0]))

        with (patch.object(visual_servo_dp, 'TablePinocchioIK', return_value=model),
              patch.object(visual_servo_dp, 'ThreadPoolExecutor', ImmediateWorker),
              patch.object(visual_servo_dp, 'play_segment', side_effect=segment),
              patch.object(visual_servo_dp, 'while_holding', side_effect=lambda work, *_: work()),
              patch.object(visual_servo_dp.time, 'monotonic', side_effect=lambda: now),
              patch.object(visual_servo_dp.time, 'monotonic_ns', side_effect=lambda: round(now * 1e9))):
            visual_servo_dp.play_pick(
                config, model, SimpleNamespace(joints=commands), client, phase, commands, poses,
                np.arange(len(commands)) / 10, SimpleNamespace(feedback=lambda: measured),
                send, threading.Event(), logs.append, 27, update_from=0)

        self.assertEqual(phases.count('right_pick_stall_lift'), 1)
        self.assertEqual(post_lift_waits[0], config['cameras']['wait_seconds'])
        event, = [row for row in logs if row['status'] == 'stall_z_lift']
        self.assertAlmostEqual(event['goal'][2][3] - event['observed_palm_xyz_m'][2], .02)
        self.assertTrue(any(row.get('tracking_grasp') and not row['prediction_converged']
                            and row['prediction_rotation_rad'] > np.deg2rad(.5)
                            for row in logs[logs.index(event) + 1:]))
        # A small prediction captured during motion needs a new stationary observation.
        in_motion, confirmed = small_prediction_times
        self.assertLess(in_motion, confirmed)
        self.assertEqual(logs[-1]['image_monotonic_ns'], confirmed)
        self.assertTrue(logs[-1]['prediction_converged'])
        self.assertLess(logs[-1]['prediction_translation_m'], .005)
        self.assertLess(logs[-1]['prediction_rotation_rad'], np.deg2rad(.5))
