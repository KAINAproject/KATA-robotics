"""Use the deployed GPU model over the private service network with robot I/O absent."""
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np

from kata.detection import RunSignal, TargetNotDetected, wrist_target
from kata.server import handler
from kata.tasks import TaskRunner
from policies.reference_replay.cupmovev3_umi import CameraFrame, Observation, UmiVisualServoClient
from policies.reference_replay.pick_place_hybrid import ROOT
from policies.reference_replay.planner import load_config


class WristServiceTests(unittest.TestCase):
    def setUp(self):
        config = load_config(Path("/kata/library/profiles/sadocupyakan-v2.json"))
        bundle = ROOT / config["refinement"]["checkpoint"]
        self.wrist = UmiVisualServoClient(config)
        self.addCleanup(self.wrist.close)
        self.wrist.health()
        self.case = json.loads((bundle / "recorded_check.json").read_text())[0]
        self.images = self.enterContext(ZipFile(bundle / "recorded_rgb.zip"))
        ok, blank = cv2.imencode(".jpg", np.zeros((720,1280,3),dtype=np.uint8))
        self.assertTrue(ok)
        self.blank = blank.tobytes()
        self.attempts = []

    def forward(self, joints):
        return np.asarray(self.case["observation"]["history"][int(joints[0])]["palms"])

    def history(self, schedule):
        def next_pair(after, stop, *, timeout):
            tick = max(after, time.monotonic_ns())
            row = len(self.attempts)
            masks = schedule[row]
            self.attempts.append(tick)
            result = []
            for idx, entry in enumerate(self.case["observation"]["history"]):
                stamp = tick - (1 - idx)*100_000_000
                cameras = []
                for camera in entry["cameras"].values():
                    jpeg = self.images.read(camera["asset"]) if masks[idx] else self.blank
                    cameras.append(CameraFrame("integration", row*2+idx+1, stamp, stamp, jpeg))
                result.append(Observation(tuple(cameras), np.full(38,idx), stamp))
            return result
        return next_pair

    def test_three_misses_from_gpu_stop_without_a_target(self):
        stop = RunSignal()
        with patch.object(self.wrist.observations, "history", self.history([(False,False)]*3)):
            with self.assertRaises(TargetNotDetected):
                wrist_target(self.wrist, "right", self, 1, stop, 1.5, 3)
        self.assertEqual(len(set(self.attempts)), 3)
        self.assertTrue(stop.is_set())

    def test_latest_view_required_then_recovers_before_third_miss(self):
        stop = RunSignal()
        with patch.object(self.wrist.observations, "history", self.history([(True,False),(False,False),(True,True)])):
            _, (action, response, _) = wrist_target(self.wrist, "right", self, 1, stop, 1.5, 3)
        self.assertEqual(len(self.attempts), 3)
        self.assertEqual(response["status"], "visual_target")
        np.testing.assert_allclose(action, self.case["expected_action"], atol=1e-6)
        self.assertFalse(stop.is_set())

    def test_task_api_reports_third_gpu_miss_and_preserves_it_on_disk(self):
        def step(executor, profile, mode, output, stop, progress):
            wrist_target(self.wrist, "right", self, 1, stop, 1.5, 3)
            raise AssertionError("A missing target was accepted")

        with TemporaryDirectory() as directory:
            runner = TaskRunner(Path("/kata/library"), Path(directory), "recorded", step)
            with patch.object(self.wrist.observations, "history", self.history([(False, False)] * 3)), \
                 ThreadingHTTPServer(("127.0.0.1", 0), handler(runner)) as server:
                worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
                worker.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}/api/"
                    rid = str(uuid4())
                    request = Request(url + "start", json.dumps({"task":"sadocupyakan-v2","request_id":rid}).encode(),
                                      headers={"Content-Type":"application/json"}, method="POST")
                    with urlopen(request, timeout=2) as response:
                        self.assertEqual(response.status, 202)
                    deadline = time.monotonic() + 8
                    while time.monotonic() < deadline:
                        with urlopen(url + "status", timeout=2) as response:
                            run = json.load(response)["run"]
                        if run["state"] == "error":
                            break
                        time.sleep(.02)
                    self.assertEqual(run["error"], {"code":"target_not_detected","source":"手首DP（right）","attempts":3})
                    self.assertEqual(run["results"], [])
                    self.assertEqual(json.loads((Path(directory) / rid / "state.json").read_text()), run)
                finally:
                    server.shutdown()
                    worker.join()
                    runner.close()
