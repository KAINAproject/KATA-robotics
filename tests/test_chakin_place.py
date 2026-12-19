import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from kata import modules, taught
from kata.detection import ObservationUnavailable, RunSignal
from kata.grasp_geometry import grasp_window, grasp_windows
from kata.skill_dialog import SkillJob
from kata.trajectory import bowl_placement, kettle_return, taught_replay
from kata.trajectory.cup_fingers import RIGHT_FINGERS


class ChakinPlacementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        data = taught.trajectory(cls.config)
        cls.commands = taught_replay.live_thumb_commands(
            data["commands"], cls.config, grasp_windows(cls.config, taught.ROOT))
        cls.times = data["time_s"]
        solver = bowl_placement.TablePinocchioIK(np.eye(4), cls.config["ik"])
        cls.palms = np.stack([solver.forward(q) for q in cls.commands])

    def test_captures_cloth_relative_to_measured_palm_before_dp_finger_closure(self):
        spec = grasp_window(taught.grasp_profile(self.config, "live"), "chakin")
        first, last = spec["grasp_frame"], self.config["chakin_placement"]["first_frame"]
        uid = str(uuid4())
        anchor = dict(run_id=uid, source="fixed_depth", side="right", frame=self.config["ee_frame"], camera="d435",
                      target="chakin", landmark="cloth_center", session_id="d435", sequence=1, monotonic_ns=8,
                      xyz_m=spec["reference_object_xyz_m"])
        sent = self.commands[first]
        measured = sent.copy()
        measured[0] += .02
        calls = []

        def ask(skill, **kwargs):
            self.assertEqual(skill, "play-motion")
            calls.append("motion")
            return dict(command=kwargs["commands"][-1], sent_ns=12, done=True)

        def feedback(motion, _):
            self.assertEqual(motion.last_receipt["sent_ns"], 9)
            calls.append("feedback")
            yield measured, 10

        job = SkillJob(dict(run_id=uid, step=1, mode="live", args=dict(first_frame=first, last_frame=last),
                            inputs=dict(io={"ready": True}, fixed_chakin=anchor,
                                        last_motion_receipt=dict(frame=first, sent_ns=9, command=sent.tolist()))), ask)
        with (TemporaryDirectory() as directory, patch.object(modules, "RUNS", Path(directory)),
              patch.object(modules, "MODE", "live"),
              patch.object(taught_replay, "load", return_value=({}, self.commands, self.times, self.palms)),
              patch.object(kettle_return, "fresh_feedback", side_effect=feedback)):
            modules.step_dir(job).mkdir(parents=True)
            result = taught_replay.replay(job, self.config, RunSignal())
        self.assertEqual(calls, ["feedback", "motion"])
        sample = result["outputs"]["chakin_in_palm"]
        self.assertEqual((sample["run_id"], sample["observed_ns"]), (uid, 10))
        pose = bowl_placement.TablePinocchioIK(np.eye(4), self.config["ik"]).forward(measured)[0]
        np.testing.assert_allclose(pose[:3, 3] + pose[:3, :3] @ sample["xyz_m"], anchor["xyz_m"], atol=1e-9)

    def replay(self, center, *, measured_at_goal=True, fresh_bowl=True, grasp=True, follow_correction=True):
        rule = self.config["chakin_placement"]
        first, last = rule["first_frame"], rule["last_frame"]
        uid = str(uuid4())
        inputs = dict(io={"ready": True}, last_motion_receipt={"frame": first, "sent_ns": 10,
                                                               "command": self.commands[first].tolist()})
        if grasp:
            inputs["chakin_in_palm"] = dict(run_id=uid, frame=self.config["ee_frame"], observed_ns=9,
                                            xyz_m=[-.0728, -.0371, .0186])
        self.calls = []
        sent = None
        approach_end = None
        tick = 100

        def ask(skill, **kwargs):
            nonlocal tick, sent, approach_end
            if skill == "assess-task-readiness":
                self.assertEqual(kwargs["recheck_id"], "F06")
                self.calls.append((skill, None))
                return dict(decision="human_check")
            if skill == "observe-grasp-bowl":
                self.calls.append((skill, None))
                self.assertEqual(kwargs, {"target": "left-cup"})
                bounds = (np.asarray(center) + [[-.055, -.056, -.023], [.055, .056, .023]]).tolist()
                return dict(source="fixed_depth", side="left", target="bowl", landmark="bowl_center", camera="d435",
                            frame=self.config["ee_frame"], run_id=uid, monotonic_ns=tick + int(fresh_bowl),
                            xyz_m=list(center), quality={"handover_cup": {"bounds": bounds}})
            self.assertEqual(skill, "play-motion")
            rows = np.asarray(kwargs["commands"])
            self.calls.append((kwargs["label"], rows))
            sent = rows[-1]
            if kwargs["label"] == "chakin_above_bowl":
                approach_end = sent
            tick += 100
            return dict(command=sent.tolist(), sent_ns=tick, done=True)

        def feedback(motion, _):
            self.calls.append(("release_feedback", None))
            if not measured_at_goal:
                q = self.commands[rule["observe_frame"]]
            else:
                q = sent.copy() if follow_correction else approach_end.copy()
                if not follow_correction:
                    q[5] += .15
            for i in range(1, 19):
                yield q, motion.last_receipt["sent_ns"] + i * 20_000_000

        job = SkillJob(dict(run_id=uid, step=1, mode="live", args=dict(first_frame=first, last_frame=last), inputs=inputs),
                       ask)
        plan = ({}, self.commands, self.times, self.palms)
        with (TemporaryDirectory() as directory, patch.object(modules, "RUNS", Path(directory)),
              patch.object(modules, "MODE", "live"), patch.object(taught_replay, "load", return_value=plan),
              patch.object(bowl_placement, "fresh_feedback", side_effect=feedback)):
            modules.step_dir(job).mkdir(parents=True)
            return taught_replay.replay(job, self.config, RunSignal())

    def test_matches_taught_ee_at_drop_for_both_live_bowl_positions(self):
        rule = self.config["chakin_placement"]
        for center in ([.2680, .0166, -.4044], [.3512, .0264, -.4053]):
            with self.subTest(center=center):
                result = self.replay(center)["chakin_placement"]
                self.assertEqual([call[0] for call in self.calls], [
                    "chakin_carry", "observe-grasp-bowl", "chakin_above_bowl", "release_feedback",
                    "chakin_release_in_bowl", "chakin_retreat",
                ])
                carry, approach, opening = (self.calls[index][1] for index in (0, 2, 4))
                for rows in (carry, approach):
                    np.testing.assert_array_equal(rows[:, RIGHT_FINGERS],
                                                  np.tile(carry[0, RIGHT_FINGERS], (len(rows), 1)))
                np.testing.assert_array_equal(opening[0], approach[-1])
                np.testing.assert_array_equal(opening[:, :7], np.tile(approach[-1, :7], (len(opening), 1)))
                self.assertGreater(np.linalg.norm(opening[-1, RIGHT_FINGERS] - opening[0, RIGHT_FINGERS]), .3)
                check = result["release_check"]
                self.assertEqual(result["cloth_position_source"], "grasp")
                self.assertTrue(check["ready"])
                self.assertGreaterEqual(check["dwell_ns"], 200_000_000)
                np.testing.assert_allclose(check["ee_from_bowl_m"], self.palms[rule["reference_release"]["frame"], 0, :3, 3]
                                           - rule["reference_bowl_opening_xyz_m"],
                                           atol=.002)
                self.assertLess(check["ee_rotation_error_rad"], rule["ee_rotation_tolerance_rad"])
                self.assertGreater(check["horizontal_error_m"], .018)

    def test_distant_bowl_warns_before_cloth_placement(self):
        with self.assertLogs(level="WARNING") as log:
            result = self.replay([.381, -.014, -.406])["chakin_placement"]
        self.assertTrue(any("所作10" in line and "位置差" in line for line in log.output))
        self.assertGreater(np.linalg.norm(result["bowl_shift_m"]), self.config["chakin_placement"]["max_shift_m"])
        self.assertTrue(result["release_check"]["ready"])

    def test_missing_bowl_blocks_but_stationary_palm_offset_only_warns(self):
        center = [.2767, .0085, -.4041]
        with self.assertRaises(ObservationUnavailable):
            self.replay(center, fresh_bowl=False)
        self.assertEqual([call[0] for call in self.calls], ["chakin_carry", "observe-grasp-bowl", "assess-task-readiness"])
        with self.assertLogs(level="WARNING"):
            result = self.replay(center, measured_at_goal=False)
        self.assertTrue(result["chakin_placement"]["release_check"]["warning"])
        self.assertIn("chakin_release_in_bowl", [call[0] for call in self.calls])

    def test_stationary_offset_warns_without_repeating_correction(self):
        with self.assertLogs(level="WARNING"):
            result = self.replay([.2767, .0085, -.4041], follow_correction=False)
        names = [call[0] for call in self.calls]
        self.assertNotIn("chakin_ee_align", names)
        self.assertIn("chakin_release_in_bowl", names)
        self.assertTrue(result["chakin_placement"]["release_check"]["warning"])

    def test_selected_placement_can_start_with_the_taught_hold(self):
        result = self.replay([.2767, .0085, -.4041], grasp=False)
        self.assertEqual(result["chakin_placement"]["cloth_position_source"], "teaching")
        self.assertTrue(result["chakin_placement"]["release_check"]["ready"])
