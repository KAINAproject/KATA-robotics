"""Run in the Foxglove image against the read-only four-camera test ring."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import cv2
import numpy as np

from kata.camera_topics import RGB_TOPICS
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


if __name__ == "__main__":
    unittest.main()
