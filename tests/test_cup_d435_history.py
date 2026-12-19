import json
from pathlib import Path
import unittest


class CupD435HistoryTest(unittest.TestCase):
    def test_depth_bowl_with_touching_finger(self):
        import numpy as np
        try:
            from policies.reference_replay.pick_place_vision import localize_depth_cup
        except (ModuleNotFoundError, ImportError) as exc:
            self.skipTest(f"Perception image required: {exc}")
        from kata.detection import NoTarget

        settings = json.loads(Path("/kata/library/cup-grasp-d435.json").read_text())["planning"]
        height, width = 200, 320
        v, u = np.indices((height, width))
        intr = dict(width=width, height=height, fx=400., fy=400., ppx=160., ppy=100.)
        mount = np.diag([1., -1., -1., 1.])
        mount[:3, 3] = [.36, -.22, .30]

        def locate(bowls, hand=False, radius_px=38, rise=38):
            depth = np.full((height, width), 740, dtype="<u2")
            for cx in bowls:
                radius = np.hypot(u-cx, v-100) / radius_px
                inside = radius <= 1
                depth[inside] = np.rint(740 - 24 - rise * radius[inside]**2)
            if hand:
                depth[97:103, 164:198] = 685
                depth[73:128, 194:254] = 681
            frame = dict(height=height, width=width, depth_scale=.001, depth_stride=depth.strides[0],
                         depth_z16=depth, calibration=dict(recorded_depth_alignment="color", color_intrinsics=intr))
            poses, _ = localize_depth_cup(frame, mount, settings)
            return poses["right_cup"][:3, 3]

        np.testing.assert_allclose(locate([128], hand=True), locate([128]), atol=.003)
        wide = locate([128], radius_px=56, rise=74)
        np.testing.assert_allclose(wide[:2], locate([128])[:2], atol=.005)
        with self.assertRaises(NoTarget):
            locate([], hand=True)
        with self.assertRaises(NoTarget):
            locate([128, 225])

    def test_live_cup_recipe_uses_one_depth_anchor_per_hand(self):
        library = Path("/kata/library")
        steps = json.loads((library / "tasks/sadocupyakan-v2.json").read_text())["steps"]
        config = json.loads((library / "profiles/sadocupyakan-v2.json").read_text())
        observations = [s["args"] for s in steps if s["skill"] == "observe-anchor"]
        self.assertEqual(observations, [{"region": "right", "cup_detector": "fixed_depth"},
                                        {"region": "handover", "cup_detector": "fixed_depth"}])
        self.assertEqual([s["args"].get("reuse_initial") for s in steps if s["skill"] == "verify-anchor"], [True, True])
        for side in ("right", "left"):
            self.assertEqual(config["grasps"][side + "-cup"]["live_checkpoint"]["bowl_position_source"], "fixed_depth")

    def test_fixed_bowl_reads_only_wrist_and_interpolated_joints_on_each_update(self):
        from concurrent.futures import ThreadPoolExecutor
        from time import monotonic_ns
        from unittest.mock import Mock, patch
        try:
            from kata import grasp_observation as obs
        except ModuleNotFoundError as exc:
            self.skipTest(f"Perception image required: {exc.name}")
        from kata.detection import RunSignal
        from kata.skill_dialog import SkillJob

        config = json.loads(Path("/kata/library/profiles/sadocupyakan-v2.json").read_bytes())
        now = monotonic_ns()
        stamps = [now-110_000_000, now-10_000_000]
        frames = [(dict(monotonic_ns=t), b"wrist") for t in stamps[::-1]]
        history = [(t+d, [q]*38) for t in stamps for d,q in ((-5_000_000, 0.), (5_000_000, 1.))]
        read_joints = Mock(return_value={"history":history})
        job = SkillJob(dict(run_id="capture", mode="live", step=7, args=dict(target="right-cup", after_ns=0)), read_joints)
        masks = obs.GraspMasks(None, {})
        with ThreadPoolExecutor(max_workers=1) as worker, patch.object(masks,"prepare"), \
                patch.object(masks,"segment",return_value=(True, ["a", "b"])), \
                patch.object(obs,"recent_wrist_frames",side_effect=lambda *a,**kw: frames.copy()), \
                patch.object(obs,"SharedMemoryRgbReader",side_effect=AssertionError("D435 reopened")):
            result = masks.history(config,job,RunSignal(),worker,locate_bowl=Mock(side_effect=AssertionError("D435 relocalized")))
        self.assertEqual(result["stamps"],stamps)
        self.assertEqual(result["joints"],[[.5]*38]*2)
        self.assertNotIn("bowl",result)
        read_joints.assert_called_once_with("read-joints", history=True)

    def test_each_wrist_uses_the_last_exposure_at_or_before_it(self):
        try:
            from kata.grasp_observation import causal_bowl_frames
        except ModuleNotFoundError as exc:
            self.skipTest(f"Perception image required: {exc.name}")

        class Ring:
            def __init__(self, exposures):
                self.frames = [
                    dict(sequence=i, session_id=session, monotonic_ns=ms*1_000_000,
                         width=1280, height=720, color=b"\xff\xd8")
                    for i, (session, ms) in enumerate(exposures, start=1)
                ]

            def read(self, sequence=None):
                return self.frames[-1 if sequence is None else sequence-1]

        stamps = [1_000_000_000, 1_100_000_000]
        cases = (
            ([(1, 950), (1, 1001), (1, 1097), (1, 1101)], [1, 3]),
            ([(1, 949), (1, 1001), (1, 1100)], None),
            ([(1, 1000), (2, 1097)], None),
            ([(1, 1000), (1, 1049), (1, 1101)], None),
        )
        for exposures, expected in cases:
            with self.subTest(exposures=exposures):
                pair = causal_bowl_frames(Ring(exposures), stamps)
                self.assertEqual([f["sequence"] for f in pair] if pair else None, expected)
