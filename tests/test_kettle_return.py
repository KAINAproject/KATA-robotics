import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from kata import modules, taught
from kata.detection import ObservationUnavailable
from kata.grasp_geometry import grasp_window
from kata.skill_dialog import SkillJob
from kata.trajectory import kettle_return as kettle, taught_replay


class KettleReturnTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        self.config["kettle_return"].pop("replay_reference", None)
        self.spec = grasp_window(taught.grasp_profile(self.config, "live"), "kettle")
        data = taught.trajectory(self.config)
        self.q, self.times = data["commands"], data["time_s"]
        self.solver = kettle.TablePinocchioIK(np.eye(4), self.config["ik"])
        self.clock = 2_000_000_000
        self.uid = str(uuid4())
        self.sent = []
        self.bias = np.zeros(38)
        self.frozen = False
        self.motion = Mock()
        self.motion.segment.side_effect = self.segment
        self.motion.feedback_sample.side_effect = self.feedback
        self.motion.stop.wait.side_effect = self.advance
        self.enterContext(patch.object(kettle, "monotonic", side_effect=lambda: self.clock / 1e9))
        self.enterContext(patch.object(kettle, "monotonic_ns", side_effect=lambda: self.clock))
        self.enterContext(patch.object(taught_replay.RemoteMotion, "for_skill", return_value=self.motion))
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(modules, "RUNS", Path(root)))
        self.palms = np.stack([self.solver.forward(q) for q in self.q])
        self.enterContext(patch.object(taught_replay, "load", return_value=({}, self.q, self.times, self.palms)))

    def advance(self, seconds):
        self.clock += round(seconds * 1e9)

    def segment(self, label, commands, times, *, first_frame):
        self.sent.append((label, commands.copy(), first_frame))
        self.advance(times[-1] - times[0])
        self.motion.last_receipt = dict(command=commands[-1].tolist(), sent_ns=self.clock)

    def feedback(self):
        return np.asarray(self.motion.last_receipt["command"]) + self.bias, (
            self.motion.last_receipt["sent_ns"] if self.frozen else self.clock)

    def replay(self, first, last, inputs, step=1, mode="live"):
        job = SkillJob(dict(run_id=self.uid, step=step, args=dict(first_frame=first, last_frame=last),
                            mode=mode, inputs=inputs), Mock(side_effect=AssertionError("unexpected observation")))
        with patch.object(modules, "MODE", mode):
            modules.step_dir(job).mkdir(parents=True)
            return taught_replay.replay(job, self.config, self.motion.stop)

    def inputs(self, frame):
        return dict(last_motion_receipt=dict(frame=frame, command=self.q[frame].tolist(), sent_ns=self.clock))

    def test_reference_mode_replays_the_original_kettle_section(self):
        self.config["kettle_return"]["replay_reference"] = True
        first, last = 630, 780
        inputs = self.inputs(first)
        inputs["last_motion_receipt"]["command"][int(kettle.LEFT_ARM[0])] += .02
        with patch.object(kettle, "place_kettle", side_effect=AssertionError("unexpected placement planning")):
            self.replay(first, last, inputs)
        (label, commands, frame), = self.sent
        self.assertEqual((label, frame), ("taught_reference", first))
        np.testing.assert_array_equal(commands[0], inputs["last_motion_receipt"]["command"])
        joined = self.config["rejoin_frames"]
        np.testing.assert_array_equal(commands[joined:], self.q[first+joined:last+1])
        np.testing.assert_array_equal(self.motion.segment.call_args.args[2], self.times[first:last+1])

    def test_no_release_with_incomplete_measured_window(self):
        with patch.object(kettle, "fresh_feedback", return_value=[(self.q[630], self.clock+1)]):
            with self.assertRaisesRegex(ObservationUnavailable, "静止"):
                self.replay(630, 780, self.inputs(630))
        self.assertEqual([label for label, _, _ in self.sent], ["kettle_return_lower"])

    def stopped_placement(self):
        # Pickup and landing encoders from the December 10 run that stopped at 12.3 mm.
        sent = np.array([.672522, -.207070, -.517392, .930104, -.350763, .895534, .164032])
        picked = [.678836, -.203135, -.572785, .917640, -.268368, .810826, .173968]
        landed = [.636492, -.205043, -.530441, .958076, -.268368, .850500, .182024]
        self.bias[kettle.LEFT_ARM] = landed - sent
        identity = dict(run_id=self.uid, session_id="depth", sequence=61268, frame=self.config["ee_frame"])
        return dict(self.inputs(630), fixed_kettle=dict(identity, source="fixed_depth", target="kettle", camera="d435",
                    side="left", landmark="body_center", xyz_m=[.530570, .187194, -.343552], monotonic_ns=self.clock-2),
                    kettle_pickup=dict(identity, measured_arm_rad=picked, sent_arm_rad=sent.tolist(), observed_ns=self.clock-1))

    def test_stable_landing_error_warns_once_and_holds_arm_during_opening(self):
        inputs = self.stopped_placement()
        # Perturb the recorded landing further to exceed the current model's 10 mm limit.
        self.bias[kettle.LEFT_ARM[0]] += .04
        with self.assertLogs(level="WARNING") as logs:
            result = self.replay(630, 780, inputs)["kettle_return"]
        self.assertTrue(result["warning"])
        self.assertIn("やかん返却", logs.output[0])
        self.assertIsNone(result["correction"])
        self.assertGreater(result["release_error_m"], self.config["kettle_return"]["position_tolerance_m"])
        self.assertEqual([s[0] for s in self.sent], ["kettle_return_lower", "kettle_return_release"])
        lower, release = [s[1] for s in self.sent]
        np.testing.assert_array_equal(release[0], lower[-1])
        opened = np.flatnonzero(np.all(release[:, kettle.LEFT_FINGERS] == release[-1, kettle.LEFT_FINGERS], axis=1))[0]
        np.testing.assert_array_equal(release[:opened+1, kettle.LEFT_ARM], np.tile(lower[-1, kettle.LEFT_ARM], (opened+1, 1)))
        seat = self.solver.forward(lower[-1])[1]
        hover = self.solver.forward(release[-1])[1]
        np.testing.assert_allclose(hover[:3, 3], seat[:3, 3] + [0, 0, self.config["kettle_return"]["clearance_m"]], atol=.002)

    def test_moving_or_stale_feedback_keeps_the_fingers_closed(self):
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                self.sent.clear()
                inputs = self.stopped_placement()
                def moving():
                    q = self.sent[0][1][-1].copy()
                    q[kettle.LEFT_ARM[0]] += .05 * (-1)**(self.clock // 20_000_000)
                    return q, self.motion.last_receipt["sent_ns"] if frozen else self.clock
                self.motion.feedback_sample.side_effect = moving
                with self.assertRaises(ObservationUnavailable):
                    self.replay(630, 780, inputs, step=2 if frozen else 1)
                self.assertEqual([s[0] for s in self.sent], ["kettle_return_lower"])

    def test_edited_seat_command_still_checks_the_original_pickup_position(self):
        inputs = self.stopped_placement()
        measured = self.q[630].copy()
        measured[kettle.LEFT_ARM] = inputs["kettle_pickup"]["measured_arm_rad"]
        nominal = self.solver.forward(measured)[1]
        target = nominal.copy()
        target[0, 3] -= .018
        landed, _ = self.solver.solve(target, measured, measured, 1)
        self.bias[kettle.LEFT_ARM] = landed[kettle.LEFT_ARM] - inputs["kettle_pickup"]["sent_arm_rad"]

        with self.assertLogs(level="WARNING"):
            result = self.replay(630, 780, inputs)["kettle_return"]
        self.assertTrue(result["warning"])
        self.assertEqual([step[0] for step in self.sent], ["kettle_return_lower", "kettle_return_release"])
        original_seat = self.solver.forward(self.sent[0][1][-1])[1]
        self.sent.clear()

        self.config["kettle_return"]["seat_offset_m"] = [.018, 0., 0.]
        result = self.replay(630, 780, inputs, step=2)["kettle_return"]
        lower, release = self.sent
        np.testing.assert_array_equal(lower[1][-1], release[1][0])
        edited_seat = self.solver.forward(lower[1][-1])[1]
        np.testing.assert_allclose(edited_seat[:3, 3] - original_seat[:3, 3], [.018, 0., 0.], atol=.002)
        np.testing.assert_array_equal(result["target_body_xyz_m"], inputs["fixed_kettle"]["xyz_m"])
        self.assertLess(result["release_error_m"], self.config["kettle_return"]["position_tolerance_m"])

    def test_edited_transfer_passes_through_the_waypoint_before_starting_descent(self):
        settings = self.config["kettle_return"]
        section = self.q[630:781]
        sent = self.q[529, kettle.LEFT_ARM]
        offset = np.array([.008, -.012, .014])
        settings = dict(settings, transfer_waypoints=[dict(progress=50, offset_m=offset.tolist())])
        marks = {}
        rows, times, seated = kettle.placement_trajectory(section, sent, self.solver, settings, landmarks=marks)
        frame = marks["waypoints"][0]["frame"]
        self.assertLess(frame, marks["hover"])
        origin = self.solver.forward(section[0])[1, :3, 3]
        hover = self.solver.forward(rows[marks["hover"]])[1, :3, 3]
        point = self.solver.forward(rows[frame])[1, :3, 3]
        np.testing.assert_allclose(point, (origin + hover) / 2 + offset, atol=.003)
        self.assertTrue(np.all(np.diff(times) > 0))
        untouched = np.delete(np.arange(38), np.r_[kettle.LEFT_ARM, kettle.LEFT_FINGERS])
        np.testing.assert_array_equal(rows[:, untouched], section[:, untouched])
        np.testing.assert_array_equal(rows[seated, kettle.LEFT_FINGERS], section[0, kettle.LEFT_FINGERS])

    def test_return_from_pour_uses_the_measured_pickup_and_one_descent(self):
        delta = np.array([-.054, -.003, -.002])
        center = self.spec["reference_object_xyz_m"] + delta
        shot = dict(target="kettle", landmark="body_center", source="fixed_depth", camera="d435",
                    frame=self.config["ee_frame"], side="left", run_id=self.uid, xyz_m=center.tolist(),
                    session_id="test-depth", sequence=2, monotonic_ns=self.clock-1)
        goal = self.palms[520, 1].copy()
        goal[:3, 3] += delta + [.008, 0., 0.]
        dp, _ = self.solver.solve(goal, self.q[520], self.q[520], 1)
        self.bias[kettle.LEFT_ARM[0]] = .035  # The measured pickup can differ from its IK command.
        inputs = self.inputs(520)
        inputs["last_motion_receipt"]["command"] = dp.tolist()
        inputs["fixed_kettle"] = shot
        inputs.update(self.replay(520, 530, inputs)["outputs"])
        pickup = inputs["kettle_pickup"]
        np.testing.assert_allclose(np.subtract(pickup["measured_arm_rad"], pickup["sent_arm_rad"]),
                                   self.bias[kettle.LEFT_ARM])
        inputs.update(self.replay(530, 630, inputs, step=2)["outputs"])
        result = self.replay(630, 780, inputs, step=3)
        self.assertEqual(result["kettle_return"]["source"], "current_pickup")
        np.testing.assert_allclose(result["kettle_return"]["estimated_body_xyz_m"], center, atol=1e-10)
        self.assertLess(result["kettle_return"]["motion_seconds"], self.times[780]-self.times[630])
        before, lower, release = self.sent[-3:]
        self.assertEqual([lower[0], release[0]], ["kettle_return_lower", "kettle_return_release"])
        np.testing.assert_array_equal(lower[1][0], before[1][-1])
        np.testing.assert_allclose(lower[1][-1, kettle.LEFT_ARM], pickup["sent_arm_rad"], atol=1e-12)
        np.testing.assert_array_equal(lower[1][:, kettle.LEFT_FINGERS],
                                      np.tile(before[1][-1, kettle.LEFT_FINGERS], (len(lower[1]), 1)))
        np.testing.assert_array_equal(release[1][0], lower[1][-1])
        np.testing.assert_array_equal(release[1][-1, kettle.LEFT_FINGERS], self.q[780, kettle.LEFT_FINGERS])
        xyz = np.stack([self.solver.forward(row)[1, :3, 3] for row in lower[1]])
        above = xyz[-1] + [0., 0., self.config["kettle_return"]["clearance_m"]]
        down = xyz[np.linalg.norm(xyz-above, axis=1).argmin():]
        self.assertGreater(len(down), 2)
        self.assertLessEqual(np.max(np.diff(down[:, 2])), 1e-5)
        self.assertLessEqual(np.max(np.linalg.norm(down[:, :2]-xyz[-1, :2], axis=1)), .002)
        self.assertEqual(result["outputs"]["last_motion_receipt"]["frame"], 780)
        np.testing.assert_array_equal(result["outputs"]["last_motion_receipt"]["command"], release[1][-1])

    def test_taught_return_changes_only_the_left_arm_and_keeps_the_release_gate(self):
        settings = self.config["kettle_return"]
        first, last = settings["first_frame"], settings["last_frame"]
        section = self.q[first:last+1]
        arm = self.q[settings["pickup_frame"], kettle.LEFT_ARM]
        native, times, seated = kettle.placement_trajectory(section, arm, self.solver, settings)
        stages = {"approach": 700, "seated": 755, "released": 770}
        replacement, new_times, new_seated = kettle.placement_trajectory(
            section, arm, self.solver, settings, return_frames=stages)
        np.testing.assert_array_equal(np.delete(native, kettle.LEFT_ARM, axis=1),
                                      np.delete(replacement, kettle.LEFT_ARM, axis=1))
        np.testing.assert_array_equal(new_times, times)
        self.assertEqual(new_seated, seated)
        np.testing.assert_allclose(replacement[seated, kettle.LEFT_ARM], arm, atol=1e-12)
        self.assertGreater(np.max(abs(native[:seated, kettle.LEFT_ARM] - replacement[:seated, kettle.LEFT_ARM])), .05)

    def test_place_only_uses_teaching_pickup_and_waits_before_releasing(self):
        inputs = self.inputs(630)
        arm, measured, center, source = kettle.pickup_reference(dict(inputs=inputs, mode="live"), self.config, self.q)
        self.assertEqual(source, "teaching_pickup")
        np.testing.assert_array_equal(arm, self.q[self.spec["recorded_until_frame"], kettle.LEFT_ARM])
        self.bias[kettle.LEFT_ARM] = measured - arm
        result = self.replay(630, 780, inputs)
        lower, release = self.sent
        np.testing.assert_array_equal(lower[1][-1], release[1][0])
        np.testing.assert_array_equal(release[1][0, kettle.LEFT_ARM], arm)
        np.testing.assert_allclose(result["kettle_return"]["estimated_body_xyz_m"], center, atol=1e-10)
        self.sent.clear()
        self.frozen = True
        with self.assertRaises(ObservationUnavailable):
            self.replay(630, 780, inputs, step=2)
        self.assertEqual([s[0] for s in self.sent], ["kettle_return_lower"])
        self.sent.clear()
        self.frozen = False
        self.bias[kettle.LEFT_ARM[0]] += .15
        with self.assertLogs(level="WARNING"):
            result = self.replay(630, 780, inputs, step=3)
        self.assertTrue(result["kettle_return"]["warning"])
        self.assertEqual([s[0] for s in self.sent], ["kettle_return_lower", "kettle_return_release"])

    def test_incomplete_pickup_cannot_fall_back_to_another_position(self):
        inputs = dict(self.inputs(630), kettle_pickup={"run_id": "another-run"})
        with self.assertRaises(ObservationUnavailable):
            self.replay(630, 780, inputs)
        self.assertFalse(self.sent)

    def test_recorded_return_lands_at_the_recorded_measured_pickup(self):
        result = self.replay(630, 780, self.inputs(630), mode="recorded")
        self.assertEqual(result["kettle_return"]["source"], "teaching_pickup")
        self.assertLess(result["kettle_return"]["release_error_m"], 1e-10)
        self.assertEqual(result["last_frame"], 780)
