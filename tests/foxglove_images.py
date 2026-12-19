"""Run in the Foxglove image against the read-only four-camera test ring."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile
import zlib

import cv2
import numpy as np

from kata.camera_topics import D435_CUP_MASK_TOPIC, DP_MASK_TOPIC, RGB_TOPICS
from kata.foxglove_images import OperatorImages, RecordedImages, live_image


class CameraImagesTest(unittest.TestCase):
    def test_each_live_ring_delivers_new_captures_and_preserves_optical_frame(self):
        cameras = json.loads(Path("/kata/library/profiles/sadocupyakan-v2.json").read_text())["cameras"]
        last, stamps = {}, {camera: [] for camera in RGB_TOPICS}
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline and any(len(s) < 2 for s in stamps.values()):
            for camera in RGB_TOPICS:
                try:
                    sample = live_image(cameras, camera, last.get(camera))
                except (BlockingIOError, FileNotFoundError, ValueError):
                    continue
                if sample is None:
                    continue
                key, ts, frame, data = sample
                expected = "wrist_" + camera if camera in ("left", "right") else camera
                self.assertEqual(frame, expected + "_color_optical_frame")
                self.assertGreater(ts, stamps[camera][-1] if stamps[camera] else 0)
                pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(pixels.shape[:2], (720, 1280))
                last[camera] = key
                stamps[camera].append(ts)
            time.sleep(.05)
        self.assertTrue(all(len(s) >= 2 for s in stamps.values()), stamps)

    def test_teaching_cursor_gaps_task_switch_and_late_subscriber(self):
        a, b = 1_000_000_000, 2_000_000_000
        pictures = {a: cv2.imencode(".jpg", np.zeros((4, 4, 3), np.uint8))[1].tobytes(),
                    b: cv2.imencode(".jpg", np.full((4, 4, 3), 170, np.uint8))[1].tobytes()}
        with (TemporaryDirectory() as directory,
              patch("kata.foxglove_images.CompressedImageChannel") as channel,
              patch("kata.foxglove_images.CompressedImage", side_effect=SimpleNamespace)):
            channel.side_effect = lambda topic: Mock(topic=topic)
            images = OperatorImages({}, Path(directory))
            self.addCleanup(images.close_recording)
            for task, camera in (("one", "left"), ("two", "right")):
                with ZipFile(Path(directory) / (task + ".zip"), "w") as archive:
                    source = dict(frame_id=f"wrist_{camera}_color_optical_frame", stamps=[a, b])
                    archive.writestr("index.json", json.dumps(dict(task=task, origin_ns=a, fps=10, images={camera:source})))
                    for stamp, data in pictures.items():
                        archive.writestr(f"images/{camera}/{stamp}.jpg", data)
            left, right = images.channels["left"], images.channels["right"]
            for camera_channel in images.channels.values():
                camera_channel.has_sinks.return_value = False
            images.update("recorded", {"task":"one"}, 0)
            images.poll()
            self.assertIsNone(images.recording)
            left.has_sinks.return_value = right.has_sinks.return_value = True
            images.poll()
            images.poll()
            left.log.assert_called_once()
            right.log.assert_not_called()
            images.on_subscribe(None, left)
            images.poll()
            self.assertEqual(left.log.call_count, 2)
            images.update("recorded", {"task":"one"}, 5)
            images.poll()
            self.assertEqual(left.log.call_count, 2)
            images.update("recorded", {"task":"one"}, 10)
            images.poll()
            self.assertEqual(bytes(left.log.call_args.args[0].data), pictures[b])
            images.update("recorded", {"task":"two"}, 0)
            images.poll()
            right.log.assert_called_once()
            self.assertEqual(bytes(right.log.call_args.args[0].data), pictures[a])
            self.assertEqual(left.log.call_count, 3)
            images.close_recording()

    def test_old_archive_still_supplies_d435_color(self):
        with TemporaryDirectory() as directory:
            with ZipFile(Path(directory) / "legacy.zip", "w") as archive:
                info = dict(task="legacy", origin_ns=1234, fps=10,
                            calibration=dict(color_intrinsics=dict(width=2, height=1)))
                archive.writestr("index.json", json.dumps(info))
                archive.writestr("1234.rgbd", bytes(4) + b"\xff\xd8old")
            reader = RecordedImages(Path(directory), "legacy")
            try:
                self.assertEqual(reader.read("d435", 0, None), (1234, 1234, "d435_color_optical_frame", b"\xff\xd8old"))
                self.assertIsNone(reader.read("gemini336", 0, None))
            finally:
                reader.archive.close()

    def test_cup_mask_delivers_observation_png_with_original_stamp_to_late_subscribers(self):
        with (TemporaryDirectory() as directory,
              patch("kata.foxglove_images.CompressedImageChannel", side_effect=lambda topic: Mock(topic=topic)),
              patch("kata.foxglove_images.CompressedImage", side_effect=SimpleNamespace)):
            runs = Path(directory)
            path = runs / "trial" / "operator-d435-cup-mask.json"
            path.parent.mkdir()
            images = OperatorImages({}, runs, runs=runs)
            for channel in (*images.channels.values(), images.dp_masks, images.cup_mask):
                channel.has_sinks.return_value = False
            images.update("live", {"run_id":"trial"}, 0)
            png = cv2.imencode(".png", np.eye(4, dtype=np.uint8)*255)[1].tobytes()
            path.write_text(json.dumps(dict(timestamp_ns=1_234_567_890, frame_id="d435_color_optical_frame",
                                            png=base64.b64encode(png).decode())))
            images.poll()
            images.cup_mask.log.assert_not_called()
            images.cup_mask.has_sinks.return_value = True
            images.poll()
            images.poll()
            images.cup_mask.log.assert_called_once()
            self.assertEqual(images.cup_mask.topic, D435_CUP_MASK_TOPIC)
            msg = images.cup_mask.log.call_args.args[0]
            self.assertEqual((msg.timestamp.sec, msg.timestamp.nsec), (1, 234567890))
            self.assertEqual((msg.frame_id, msg.format, bytes(msg.data)), ("d435_color_optical_frame", "png", png))
            images.on_subscribe(None, images.cup_mask)
            images.poll()
            self.assertEqual(images.cup_mask.log.call_count, 2)
            images.update("live", {"run_id":"next"}, 0)
            images.poll()
            self.assertEqual(images.cup_mask.log.call_count, 2)

    def test_dp_mask_topic_keeps_left_and_right_histories_separate(self):
        def encode(pixels):
            return base64.b64encode(zlib.compress(np.packbits(pixels).tobytes())).decode()

        with (TemporaryDirectory() as directory,
              patch("kata.foxglove_images.CompressedImageChannel", side_effect=lambda topic: Mock(topic=topic)),
              patch("kata.foxglove_images.CompressedImage", side_effect=SimpleNamespace)):
            runs = Path(directory)
            run = runs / "trial"
            run.mkdir()
            images = OperatorImages({}, runs, runs=runs)
            for channel in images.channels.values():
                channel.has_sinks.return_value = False
            images.dp_masks.has_sinks.return_value = True
            left = np.zeros((2, 224, 392), dtype=np.uint8)
            right = np.zeros((2, 2, 224, 392), dtype=np.uint8)
            left[0, 20, 20] = left[1, 21, 21] = 1
            right[0, 1, 30, 30] = right[1, 0, 31, 31] = 1
            for side, layers, masks in (("left", 1, left), ("right", 2, right)):
                (run / f"operator-dp-masks-{side}.json").write_text(json.dumps(
                    dict(target=f"{side}-cup", step=4, timestamp_ns=10**9, shape=[224, 392],
                         layers=layers, masks=[encode(mask) for mask in masks])))
            images.update("live", {"run_id":run.name}, 0)
            images.poll()
            images.poll()
            images.dp_masks.log.assert_called_once()
            self.assertEqual(images.dp_masks.topic, DP_MASK_TOPIC)
            message = images.dp_masks.log.call_args.args[0]
            self.assertEqual(message.format, "png")
            image = cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(image[28+20, 78+20], [255, 255, 255])
            np.testing.assert_array_equal(image[28+21, 78+21], [0, 0, 0])
            np.testing.assert_array_equal(image[28+230+21, 78+21], [255, 255, 255])
            np.testing.assert_array_equal(image[28+30, 476+30], [0, 165, 255])
            np.testing.assert_array_equal(image[28+230+31, 476+31], [255, 255, 255])
            images.on_subscribe(None, images.dp_masks)
            images.poll()
            self.assertEqual(images.dp_masks.log.call_count, 2)
            images.update("live", {"run_id":"next-trial"}, 0)
            images.poll()
            blank = cv2.imdecode(np.frombuffer(images.dp_masks.log.call_args.args[0].data, np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(blank[28+20, 78+20], [28, 28, 28])


if __name__ == "__main__":
    unittest.main()
