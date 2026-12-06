import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kata import taught
from kata.grasp_geometry import grasp_windows
from kata.tasks import TaskCatalog
from kata.trajectory import taught_replay


class TaughtReferenceTest(unittest.TestCase):
    def test_complete_episode_and_skills(self):
        library = Path("/kata/library")
        config = json.loads((library / "profiles/sadocomplete.json").read_text())
        info = taught.bundle(config)
        self.assertEqual((info["session"], info["episode"], len(info["parts"])), ("sadoCompletev0.1", 6, 5))
        self.assertLess(max(info["max_gap_ns"].values()), 100_000_000)
        data = taught.asset(config, "trajectory.npz")
        self.assertEqual(data["commands"].shape, (2673,38))
        self.assertEqual(float(data["time_s"][-1]), 267.2)
        catalog = TaskCatalog(library)
        task = catalog.tasks["sadocomplete"]
        self.assertIn("teaching_events", task)
        self.assertNotIn("steps", task)
        with self.assertRaisesRegex(ValueError, "Qwen"):
            catalog.steps("sadocomplete", "start")
        self.assertEqual({k:s["side"] for k,s in config["grasps"].items()},
                         {"right-cup":"right","kettle":"left","left-cup":"left","chakin":"right"})
        for spec in grasp_windows(config,taught.ROOT).values():
            data = taught.arrays(spec["wrist_path"],spec["wrist_sha256"])
            stamps = data["stamps"]
            self.assertEqual(data["joints"].shape, (len(stamps),38))
            self.assertTrue(np.all(np.diff(stamps)>0))
            self.assertEqual(data["offsets"][-1],len(data["jpegs"]))
            for frame in (spec["start_frame"],spec["grasp_frame"],spec["recorded_until_frame"]):
                tick = info["origin_ns"] + frame * (10**9//info["fps"])
                self.assertLessEqual(np.abs(stamps-tick).min(),50_000_000)
        # Prior runs use the wrist windows and detector contract saved in their profile.
        from kata.observations import recorded_cup_history
        old = dict(config, grasps={k:dict(s,start_frame=s["recorded_from_frame"]) for k,s in config["grasps"].items()})
        for name in ("right-cup","left-cup"):
            first = old["grasps"][name]["start_frame"]
            pair = recorded_cup_history(old, name, first, 0)
            fresh = recorded_cup_history(old, name, first, pair[-1].monotonic_ns+1)
            self.assertGreater(fresh[-1].monotonic_ns, pair[-1].monotonic_ns)
            self.assertTrue(75_000_000 <= pair[1].monotonic_ns-pair[0].monotonic_ns <= 125_000_000)
            self.assertEqual(pair[1].joints.shape,(38,))
        self.assertEqual(catalog.steps("sadocomplete", "home")[0]["profile"], "sadocomplete")

    def test_reference_rejoins_the_command_actually_sent_by_dp(self):
        commands = np.zeros((12,38))
        commands[:,1] = np.arange(12)*.02
        times = np.arange(12)*.1
        last = commands[4].copy()
        last[0] = .3
        config = dict(grasps={"kettle":{"start_frame":2,"end_frame":4}}, rejoin_frames=3)
        job = dict(args={"after":"kettle"}, inputs={"last_motion_receipt":{"frame":4,"command":last.tolist()}})
        motion = Mock()
        with patch.object(taught_replay, "load", return_value=(None,commands,times,None)), \
             patch.object(taught_replay.RemoteMotion, "for_skill", return_value=motion), \
             patch.object(taught_replay, "boundary_result"):
            taught_replay.replay(job, config, None)
            _, played, stamps = motion.segment.call_args.args
            np.testing.assert_array_equal(played[0], last)
            np.testing.assert_array_equal(played[3:], commands[7:])
            np.testing.assert_array_equal(stamps, times[4:])
            self.assertTrue(np.all(np.diff(played[:4,0]) < 0))
            job["inputs"]["last_motion_receipt"]["frame"] = 3
            with self.assertRaisesRegex(ValueError, "handoff frames"):
                taught_replay.replay(job, config, None)
            job["args"] = {}
            with self.assertRaisesRegex(ValueError, "DP interval"):
                taught_replay.replay(job, config, None)
            self.assertEqual(motion.segment.call_count, 1)
