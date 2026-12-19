from concurrent.futures import Future
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from kata import modules
from kata.detection import RunSignal
from kata.trajectory import reference_ik
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.reference_replay.pick_place_hybrid import ROOT, load_reference, plan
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
        checkpoint = ROOT / config['refinement']['checkpoint'] / 'refinement.json'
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

    def test_left_ik_checks_the_open_thumb_before_starting_the_approach(self):
        config = load_config(CONFIG)
        reference = load_reference(config)
        begin = config['planning']['handover_observation_frame']
        thumb = KAINA_COMMAND_NAMES.index('left_thumb_mpa')
        angle = -.41745245456695557
        closed = reference.joints[begin].copy()
        opened = closed.copy()
        opened[thumb] = angle
        readings = iter([closed] + [opened]*16 + [reference.joints[reference.phases[2].commit]]*16)
        calls = []

        class Job(dict):
            def ask(self, skill, **args):
                calls.append((skill, args))
                if skill == 'read-joints':
                    return dict(joints=next(readings).tolist(), stamp=len(calls)*20_000_000)
                return dict(command=args['commands'][-1], sent_ns=len(calls))

        report = dict(cup_handover_refresh_frame=begin, kettle_reference_frames=[144, 325],
                      anchors={k: dict(current=v) for k, v in reference.anchors.items()},
                      urdf_sha256='urdf', joint_contract_sha256='joints')
        job = Job(run_id=str(uuid4()), mode='live', step=10, operation='approach',
                  args=dict(side='left', ik_only=True, live_thumb_mpa_rad=angle),
                  inputs=dict(plan=2, io=dict(ready=True),
                              handover=dict(coordinate_frame=config['ee_frame'], frame=dict(monotonic_ns=2),
                                            anchors=dict(handover_cup=reference.anchors['handover_cup'])),
                              boundary_receipt=dict(frame=begin, sent_ns=1, command=closed.tolist())))
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / job['run_id'] / 'step-10').mkdir(parents=True)
            planned = (report, reference.joints, reference_ik.timing(config, reference.joints), reference.poses)
            with (patch('kata.trajectory.kettle_return.monotonic_ns', lambda: len(calls)*20_000_000),
                  patch.object(modules, 'MODE', 'live'), patch.object(modules, 'RUNS', Path(root)),
                  patch.object(reference_ik, 'MODE', 'live'), patch.object(reference_ik, 'load_plan', return_value=planned)):
                outcome = reference_ik.approach(job, config, reference, RunSignal())

        self.assertEqual([skill for skill, _ in calls],
                         ['play-motion'] + ['read-joints']*17 + ['play-motion'] + ['read-joints']*16)
        opening, approach = [args for skill, args in calls if skill == 'play-motion']
        self.assertEqual((opening['label'], approach['label']), ('left_thumb_open', 'left_approach'))
        path = np.asarray(opening['commands'])
        np.testing.assert_array_equal(path[0], closed)
        np.testing.assert_array_equal(path[-1], opened)
        np.testing.assert_array_equal(np.delete(path, thumb, axis=1), np.tile(np.delete(closed, thumb), (len(path), 1)))
        np.testing.assert_array_equal(approach['commands'][0], opened)
        np.testing.assert_array_equal(np.asarray(approach['commands'])[:, thumb], angle)
        self.assertEqual(outcome['outputs']['approach_receipt']['command'], approach['commands'][-1])

    def test_live_dp_uses_preopened_right_thumb_and_taught_left_thumb(self):
        config = load_config(CONFIG)
        reference = load_reference(config)
        refresh = config['planning']['handover_observation_frame']
        report = dict(cup_handover_refresh_frame=refresh, kettle_reference_frames=[144, 325],
                      anchors={k: dict(current=v) for k, v in reference.anchors.items()},
                      urdf_sha256='urdf', joint_contract_sha256='joints')
        plan = (report, reference.joints, reference_ik.timing(config, reference.joints), reference.poses)
        for hand, (side, begin) in enumerate((('right', 0), ('left', refresh))):
            with self.subTest(side=side), tempfile.TemporaryDirectory() as root:
                thumb = KAINA_COMMAND_NAMES.index(side + '_thumb_mpa')
                pick = reference.phases[2 * hand]
                start = reference.joints[begin]
                expected = reference.joints[:, thumb].copy()
                readings = [reference.joints[pick.commit]]*17
                if side == 'right':
                    expected[begin:pick.commit] = config['cup_pick']['thumb_open_mpa_rad']['right']
                    opened = start.copy()
                    opened[thumb] = expected[begin]
                    readings[:0] = [opened]*16
                feedback = iter(readings)
                calls = []

                class Job(dict):
                    def ask(self, skill, **args):
                        calls.append((skill, args))
                        if skill == 'read-joints':
                            return dict(joints=next(feedback).tolist(), stamp=len(calls)*20_000_000)
                        if skill == 'begin-motion':
                            self.approach = args
                            return dict(done=False)
                        packet, frame = (args, -1) if skill == 'play-motion' else (self.approach, 2)
                        return dict(done=True, command=packet['commands'][frame], elapsed=packet['times'][frame],
                                    sent_ns=len(calls))

                job = Job(run_id=str(uuid4()), mode='live', step=6, operation='approach',
                          args=dict(side=side),
                          inputs=dict(plan=2, io=dict(ready=True),
                                      handover=dict(coordinate_frame=config['ee_frame'], frame=dict(monotonic_ns=2),
                                                    anchors=dict(handover_cup=reference.anchors['handover_cup'])),
                                      boundary_receipt=dict(frame=begin, sent_ns=1, command=start.tolist())))
                directory = Path(root) / job['run_id'] / 'step-6'
                directory.mkdir(parents=True)
                with (patch('kata.trajectory.kettle_return.monotonic_ns', lambda: len(calls)*20_000_000),
                  patch.object(modules, 'MODE', 'live'), patch.object(modules, 'RUNS', Path(root)),
                      patch.object(reference_ik, 'MODE', 'live'), patch.object(reference_ik, 'load_plan', return_value=plan)):
                    result = reference_ik.approach(job, config, reference, RunSignal())

                opening_calls = ['play-motion'] + ['read-joints']*16 if side == 'right' else []
                self.assertEqual([skill for skill, _ in calls], opening_calls + ['begin-motion', 'read-motion'] + ['read-joints']*17)
                if side == 'right':
                    self.assertEqual(calls[0][1]['label'], 'right_thumb_open')
                    np.testing.assert_array_equal(calls[0][1]['commands'][0], start)
                    np.testing.assert_array_equal(calls[0][1]['commands'][-1], job.approach['commands'][0])
                np.testing.assert_array_equal(np.asarray(job.approach['commands'])[:, thumb], expected[begin:pick.commit])
                receipt = result['outputs']['approach_receipt']
                self.assertEqual(receipt['frame'], begin + 2)
                self.assertEqual(receipt['command'][thumb], expected[receipt['frame']])
                with np.load(directory / 'approach.npz', allow_pickle=False) as saved:
                    commands = saved['commands']
                    np.testing.assert_array_equal(commands[receipt['frame']], receipt['command'])
                    np.testing.assert_array_equal(commands[pick.commit:, thumb], reference.joints[pick.commit:, thumb])

    def test_live_cup_carry_closes_thumb_mpf_and_cm_before_mpa_on_both_hands(self):
        config = load_config(CONFIG)
        reference = load_reference(config)
        self.assertTrue(config["cup_pick"]["thumb_mpf_first"])
        skills = json.loads((CONFIG.parents[1] / "skills.json").read_bytes())
        self.assertIn("read-joints", skills["carry-cup-ik"]["uses"])
        for pick in reference.phases[::2]:
            with self.subTest(side=pick.side):
                mpf = KAINA_COMMAND_NAMES.index(pick.side + "_thumb_mpf")
                mpa = KAINA_COMMAND_NAMES.index(pick.side + "_thumb_mpa")
                cm = KAINA_COMMAND_NAMES.index(pick.side + "_thumb_cm")
                commands = reference.joints.copy()
                opened = commands[pick.handoff].copy()
                opened[[mpf, mpa, cm]] = 0.
                closed = commands[pick.hold_until].copy()
                mpf_only = opened.copy()
                mpf_only[mpf] = closed[mpf]
                confirm = opened.copy()
                confirm[[cm, mpf]] = closed[[cm, mpf]]
                if pick.side == "right":
                    index = [KAINA_COMMAND_NAMES.index("right_index_" + j) for j in ("mp", "pip")]
                    confirm[index] = closed[index]
                handoff = dict(pick=asdict(pick), end=pick.hold_until, rejoin_by=pick.hold_until)
                job = dict(args=dict(side=pick.side), inputs=dict(
                    approach=6, correction_receipt=dict(frame=pick.commit, command=opened.tolist())))
                motion = Mock()
                motion.job = dict(mode="live")
                motion.feedback_sample.side_effect = [(q, (i+1)*20_000_000)
                    for i, q in enumerate([mpf_only] + [confirm]*16 + [closed]*200)]
                def sent_segment(label, rows, times, **kwargs):
                    motion.last_command = rows[-1].copy()
                    motion.last_receipt = dict(sent_ns=motion.feedback_sample.call_count*20_000_000,
                                               command=motion.last_command.tolist())
                motion.segment.side_effect = sent_segment
                with (patch('kata.trajectory.kettle_return.monotonic_ns', lambda: motion.feedback_sample.call_count*20_000_000),
                      patch.object(reference_ik, "MODE", "live"),
                      patch.object(reference_ik, "load_approach", return_value=(handoff, dict(
                          commands=commands, times=reference_ik.timing(config, commands)))),
                      patch.object(reference_ik, "step_dir", return_value=Path("/unused")),
                      patch.object(reference_ik, "read", return_value=dict(approach_step=6, side=pick.side, sha256="")),
                      patch.object(reference_ik, "read_arrays", return_value=dict(commands=opened[None])),
                      patch.object(reference_ik.RemoteMotion, "for_skill", return_value=motion),
                      patch.object(reference_ik, "boundary_result")):
                    reference_ik.carry(job, config, RunSignal())

                flex, carry = [call.args for call in motion.segment.call_args_list]
                self.assertEqual((flex[0], carry[0]), (pick.side + "_thumb_mpf_close", pick.side + "_carry_place"))
                np.testing.assert_array_equal(flex[1][0], opened)
                np.testing.assert_array_equal(flex[1][:, mpa], opened[mpa])
                np.testing.assert_array_equal(flex[1][-1], confirm)
                np.testing.assert_allclose(flex[1][:, cm] / closed[cm], flex[1][:, mpf] / closed[mpf])
                np.testing.assert_array_equal(carry[1][0], flex[1][-1])
                np.testing.assert_array_equal(carry[1][:, mpf], closed[mpf])
                np.testing.assert_array_equal(carry[1][:, cm], closed[cm])
                np.testing.assert_array_equal(carry[1][-1], closed)
                expected = 17
                if pick.side == "left":
                    expected += 1 + round(config["execution"]["settle_seconds"]*50)
                self.assertEqual(motion.feedback_sample.call_count, expected)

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
        last_motion = []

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
            last_motion[:] = [now]

        with (patch.object(visual_servo_dp, 'TablePinocchioIK', return_value=model),
              patch.object(visual_servo_dp, 'ThreadPoolExecutor', ImmediateWorker),
              patch.object(visual_servo_dp, 'play_segment', side_effect=segment),
              patch.object(visual_servo_dp, 'while_holding', side_effect=lambda work, *_: work()),
              patch.object(visual_servo_dp.time, 'monotonic', side_effect=lambda: now),
              patch.object(visual_servo_dp.time, 'monotonic_ns', side_effect=lambda: round(now * 1e9))):
            visual_servo_dp.play_pick(
                config, model, SimpleNamespace(joints=commands), client, phase, commands, poses,
                np.arange(len(commands)) / 10, SimpleNamespace(
                    feedback=lambda: measured, feedback_sample=lambda: (measured, round(now * 1e9))),
                send, threading.Event(), logs.append, 27, update_from=0)

        self.assertEqual(phases.count('right_pick_stall_lift'), 1)
        self.assertEqual(post_lift_waits[0], config['cameras']['wait_seconds'])
        event, = [row for row in logs if row['status'] == 'stall_z_lift']
        self.assertAlmostEqual(event['goal'][2][3] - event['observed_palm_xyz_m'][2], .02)
        # Residual prediction never extends a finished approach. Hold the final command
        # until the post-motion measurements have been stationary for the full window.
        self.assertFalse(logs[-1]['prediction_converged'])
        self.assertGreater(logs[-1]['prediction_rotation_rad'], np.deg2rad(.5))
        self.assertGreaterEqual(now - last_motion[0], .3)
