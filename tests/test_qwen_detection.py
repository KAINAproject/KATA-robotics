import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kata.detection import NoTarget, ObservationUnavailable, RunSignal, TargetNotDetected, find_target
from kata.qwen_detection import MODEL, recover_d435, search_box
from kata.scene import capture_cup


def response(box):
    return dict(model=MODEL, done_reason="stop", message=dict(content=json.dumps({"bbox_2d": box})))


class QwenDetectionTest(unittest.TestCase):
    def test_distant_occupied_bowl_uses_fresh_depth_in_the_same_session(self):
        rule = dict(reference_bowl_center=dict(xyz_m=[.26255611, .01253233, -.39124230]), max_shift_m=.15)
        candidate, confirmed = np.eye(4), np.eye(4)
        candidate[:3, 3] = [.48962121, .03523076, -.40268598]
        confirmed[:3, 3] = [.23183153, .01062704, -.38851751]

        def observe(session, stamp):
            camera = Mock()
            camera.d435_scene.side_effect = [dict(session_id=5, sequence=6191, monotonic_ns=100),
                                             dict(session_id=session, sequence=6192, monotonic_ns=stamp)]
            with patch("kata.scene.localize_cup", return_value=({"handover_cup": candidate}, {})), \
                    patch("kata.scene.localize_depth_cup", return_value=({"handover_cup": confirmed}, {})):
                result = capture_cup(dict(detection_attempts=3, planning={}), camera, None, RunSignal(), 0,
                                     handover=True, allow_contents=True, placement=rule, qwen=True)
            self.assertEqual([(c.kwargs["depth_only"], c.kwargs["after_ns"])
                              for c in camera.d435_scene.call_args_list], [(False, 0), (True, 100)])
            return result

        frame, (anchors, quality) = observe(5, 200)
        self.assertEqual(frame["sequence"], 6192)
        np.testing.assert_array_equal(anchors["handover_cup"], confirmed)
        self.assertAlmostEqual(quality["bowl_recheck"]["distance_m"] * 1000, 228.48, places=2)
        with self.assertRaisesRegex(ValueError, "再起動"):
            observe(6, 200)
        with self.assertRaises(ObservationUnavailable):
            observe(5, 100)

    def test_downsample_only_the_prompt_and_keep_depth_coordinates(self):
        import base64
        import cv2
        color = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1].tobytes()
        frame = dict(width=1280, height=720, color=color)
        with patch("kata.qwen_detection.request_json", return_value=response([250, 250, 750, 750])) as ask:
            box = search_box(frame, "kensui", RunSignal(), [320, 180, 960, 540])
        payload = ask.call_args.args[2]
        message = payload["messages"][0]
        jpeg = base64.b64decode(message["images"][0])
        self.assertEqual(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape[:2], (432, 768))
        self.assertIn("[250, 250, 750, 750]", message["content"])
        self.assertEqual(payload["keep_alive"], -1)
        self.assertEqual(box, [320, 180, 960, 540])
        self.assertIs(frame["color"], color)

    def test_color_response_is_validated_and_converted_to_pixels(self):
        frame = dict(width=640, height=480, color=b"image")
        with patch("kata.qwen_detection.request_json", return_value=response([250, 250, 750, 750])) as ask:
            self.assertEqual(search_box(frame, "chakin", RunSignal()), [160, 120, 480, 360])
            self.assertEqual(ask.call_args.args[2]["messages"][0]["images"], ["aW1hZ2U="])
        for invalid in (None, [10, 250, 20, 120], [-5, 5, 90, 90], [True, 10, 200, 200]):
            with self.subTest(box=invalid), patch("kata.qwen_detection.request_json", return_value=response(invalid)):
                with self.assertRaises(NoTarget):
                    search_box(frame, "chakin", RunSignal())

    def test_ambiguous_bowls_recover_with_a_fresh_depth_observation(self):
        geometry = Path("/kata/library/cup-grasp-d435.json")
        config = dict(json.loads(geometry.read_bytes()), detection_attempts=2)
        height, width = 480, 640
        v, u = np.ogrid[:height, :width]
        depth = np.full((height, width), 595, dtype="<u2")
        for cx in (260, 440):
            rr = ((u - cx) ** 2 + (v - 370) ** 2) / 42**2
            depth[rr <= 1] = 575 - 46 * rr[rr <= 1]
        mount = np.diag([1., -1., -1., 1.])
        mount[:3, 3] = [.45, 0, .15]
        calibration = dict(recorded_depth_alignment="color", color_intrinsics=dict(
            width=width, height=height, fx=400, fy=400, ppx=320, ppy=240))
        captures = []

        def capture(*, after_ns, stop, depth_only):
            sequence = len(captures) + 1
            captures.append(depth_only)
            return dict(width=width, height=height, depth_z16=depth.tobytes(), depth_scale=.001, depth_stride=2 * width,
                        calibration=calibration, color=b"rgb", session_id=5, monotonic_ns=after_ns + 1, sequence=sequence)

        camera = Mock()
        camera.d435_scene.side_effect = capture
        stop = RunSignal()
        on_mask = Mock()
        with patch("kata.qwen_detection.request_json", return_value=response([331, 671, 483, 870])) as ask:
            frame, (anchors, quality) = capture_cup(config, camera, mount, stop, 0,
                                                     depth_only=True, qwen=True, on_mask=on_mask)
        self.assertFalse(stop.is_set())
        self.assertEqual(captures, [True, True, False, True])
        ask.assert_called_once()
        self.assertEqual(frame["sequence"], 4)
        self.assertEqual(quality["qwen_recovery"]["color_sequence"], 3)
        np.testing.assert_allclose(anchors["right_cup"][:3, 3], [.369, -.1755, -.402], atol=.007)
        self.assertIs(on_mask.call_args.args[0], frame)
        self.assertTrue(on_mask.call_args.args[1][370//2, 260//2 + 8])
        self.assertFalse(on_mask.call_args.args[1][370//2, 440//2 + 8])

    def test_different_measured_position_cannot_recover(self):
        failed = dict(monotonic_ns=10, session_id=5)
        acquire = Mock(side_effect=[dict(sequence=20), dict(sequence=28)])
        locate = Mock(side_effect=[(np.zeros(3), {}), (np.array([.02, 0., 0.]), {})])
        with patch("kata.qwen_detection.search_box", return_value=[10, 10, 40, 50]), \
                self.assertRaises(NoTarget):
            recover_d435(acquire, failed, "chasen", locate, RunSignal())
        self.assertEqual(acquire.call_args_list[0].kwargs, dict(depth_only=False, session=5))
        self.assertEqual(acquire.call_args_list[1].kwargs, dict(depth_only=True, session=5))

    def test_no_qwen_region_closes_the_wait_before_depth(self):
        acquire = Mock(return_value=dict(width=640, height=480, sequence=3, color=b"rgb"))
        events = []
        def report(event, message, **details):
            events.append(event)
        def no_box(*args, **kwargs):
            self.assertEqual(events, ["qwen_started"])
            return response(None)
        locate = Mock()
        with patch("kata.qwen_detection.request_json", side_effect=no_box), self.assertRaises(NoTarget):
            recover_d435(acquire, dict(monotonic_ns=1, session_id="test"), "chakin", locate, RunSignal(), progress=report)
        self.assertEqual(events, ["qwen_started", "qwen_no_region"])
        locate.assert_not_called()

    def test_missing_depth_after_qwen_still_stops_and_normal_success_skips_qwen(self):
        recover = Mock(side_effect=NoTarget("no depth in box"))
        stop = RunSignal()
        acquire = lambda cutoff: (cutoff + 1, "frame")
        miss = Mock(side_effect=NoTarget())
        with self.assertRaises(TargetNotDetected) as caught:
            find_target("D435", 2, 0, stop, acquire, miss, recover=recover)
        self.assertIs(stop.failure, caught.exception)
        self.assertEqual(caught.exception.attempts, 3)
        recover.assert_called_once_with("frame")
        recover.reset_mock()
        self.assertEqual(find_target("D435", 2, 0, RunSignal(), acquire, len, recover=recover), ("frame", 5))
        recover.assert_not_called()

    def test_stop_during_qwen_cannot_return_an_anchor(self):
        stop = RunSignal()

        def recover(_):
            stop.set()
            return "later frame", "anchor"

        with self.assertRaises(InterruptedError):
            find_target("D435", 1, 0, stop, lambda _: (1, "frame"), Mock(side_effect=NoTarget()), recover=recover)
        self.assertIsNone(stop.failure)
