import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from kata import taught
from kata.detection import ObservationUnavailable, RunSignal, TargetNotDetected
from kata.skill_dialog import SkillJob
from kata.trajectory import artifacts, taught_replay


class KensuiGraspTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        self.rule = self.config["kensui_grasp"]
        self.first, self.observe, self.preclosure, self.carry, self.last = (
            self.rule[k] for k in ("first_frame", "observe_frame", "preclosure_frame", "carry_frame", "last_frame"))
        data = taught.trajectory(self.config)
        self.commands, self.times = data["commands"], data["time_s"]
        self.solver = taught_replay.TablePinocchioIK(np.eye(4), self.config["ik"])
        self.palms = np.stack([self.solver.forward(command) for command in self.commands])
        self.mpa = data["names"].tolist().index("left_thumb_mpa")
        self.shift = np.array([.002, -.058, -.017])
        self.shot = dict(target="kensui", landmark="rim_center", side="left", source="fixed_depth", camera="d435",
                         frame=self.config["ee_frame"], run_id="test", monotonic_ns=15, session_id="d435", sequence=2,
                         xyz_m=(np.asarray(self.rule["taught_rim_xyz_m"]) + self.shift).tolist())
        self.calls = []
        self.feedback_is_fresh = True
        self.detected = True

    def ask(self, skill, **args):
        self.calls.append(skill)
        if skill == "play-motion":
            self.receipt = dict(sent_ns=10 * len(self.calls), command=args["commands"][-1])
            self.played.append(np.asarray(args["commands"]))
            return self.receipt
        if skill == "observe-grasp-kensui":
            self.assertEqual(args["after_ns"], self.receipt["sent_ns"])
            if not self.detected:
                raise TargetNotDetected("D435・建水", 3)
            return self.shot
        self.assertEqual(skill, "read-joints")
        stamp = self.receipt["sent_ns"] + self.calls.count("read-joints") * 20_000_000 * int(self.feedback_is_fresh)
        return dict(stamp=stamp, joints=self.receipt["command"])

    def replay(self, first, last, inputs=None):
        if inputs is None:
            self.played = []
            inputs = dict(last_motion_receipt=dict(frame=first, command=self.commands[first].tolist(), sent_ns=1))
        job = SkillJob(dict(mode="live", run_id="test", step=1 if first == self.first else 2, operation="replay-taught",
                            args=dict(first_frame=first, last_frame=last),
                            inputs=dict(io=dict(ready=True), **inputs)), self.ask)
        with (TemporaryDirectory() as tmp, patch.object(artifacts, "step_dir", return_value=Path(tmp)),
              patch("kata.trajectory.kettle_return.monotonic_ns", side_effect=lambda: self.receipt["sent_ns"] + self.calls.count("read-joints")*20_000_000),
              patch.object(taught_replay.preview, "section"),
              patch.object(taught_replay, "load", return_value=({}, self.commands, self.times, self.palms))):
            return taught_replay.replay(job, self.config, RunSignal())["outputs"]

    def test_new_observation_retargets_pick_and_carry_with_the_left_mpa_open(self):
        picked = self.replay(self.first, self.carry)
        self.assertEqual(picked["fixed_kensui"], self.shot)
        self.replay(self.carry, self.last, picked)
        self.assertEqual(self.calls, ["play-motion", "observe-grasp-kensui", "play-motion"] +
                         ["read-joints"]*16 + ["play-motion", "play-motion"])
        retreat, approach, closure, carry = self.played
        np.testing.assert_array_equal(retreat, self.commands[self.first:self.observe+1])
        np.testing.assert_array_equal(approach[-1], closure[0])
        np.testing.assert_array_equal(closure[-1], carry[0])
        np.testing.assert_array_equal(closure[:, self.mpa], self.rule["thumb_mpa_rad"])
        np.testing.assert_array_equal(carry[:, self.mpa], self.rule["thumb_mpa_rad"])
        others = np.setdiff1d(np.arange(self.commands.shape[1]), [*taught_replay.ARM_INDICES[1], self.mpa])
        np.testing.assert_array_equal(closure[:, others], self.commands[self.preclosure:self.carry+1, others])
        for frame, command in ((self.preclosure, closure[0]), (self.last, carry[-1])):
            actual = self.solver.forward(command)[1, :3, 3] - self.palms[frame, 1, :3, 3]
            self.assertLessEqual(np.linalg.norm(actual - self.shift), self.config["ik"]["position_tolerance_m"])

    def test_detection_failure_and_stale_observation_stop_before_approach(self):
        self.detected = False
        with self.assertRaises(TargetNotDetected):
            self.replay(self.first, self.carry)
        self.assertEqual(self.calls, ["play-motion", "observe-grasp-kensui"])

        self.calls.clear()
        self.detected = True
        self.shot["monotonic_ns"] = 10
        with self.assertRaises(ObservationUnavailable):
            self.replay(self.first, self.carry)
        self.assertEqual(self.calls, ["play-motion", "observe-grasp-kensui"])

    def test_stale_thumb_feedback_stops_before_closure(self):
        self.feedback_is_fresh = False
        self.config["execution"]["settle_seconds"] = 0
        with self.assertRaisesRegex(ObservationUnavailable, "親指.*静止"):
            self.replay(self.first, self.carry)
        self.assertEqual(self.calls, ["play-motion", "observe-grasp-kensui", "play-motion"])
