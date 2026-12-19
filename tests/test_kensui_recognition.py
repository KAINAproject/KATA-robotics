import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from kata import kensui_observation, modules, taught
from kata.detection import NoTarget, ObservationUnavailable, RunSignal, TargetNotDetected


class KensuiRecognitionTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(modules, "RUNS", root))
        self.enterContext(patch.object(modules, "MODE", "live"))
        self.run_id = str(uuid4())
        self.directory = root / self.run_id
        (self.directory / "profiles").mkdir(parents=True)
        config = dict(ee_frame="robot", detection_attempts=3, kensui_grasp=dict(d435={}),
                      cameras=dict(d435="test", max_age_ms=300, wait_seconds=1))
        (self.directory / "profiles/test.json").write_text(json.dumps(config))
        self.sequence = 0
        self.session = "camera"
        self.stop = RunSignal()
        self.mount = None
        self.geometry = dict(planning={}, ee_frame="robot")
        self.image = dict(width=640, height=480, calibration={})
        camera = Mock()
        camera.d435_scene.side_effect = self.frame
        self.enterContext(patch.object(kensui_observation, "LiveCameras", return_value=camera))
        self.detector = self.enterContext(patch.object(kensui_observation, "kensui_pour_rim"))
        self.box = self.enterContext(patch("kata.qwen_detection.search_box"))
        self.detector.return_value = (np.array([.32, .40, -.37]), {})

    def frame(self, *, after_ns, stop, depth_only):
        self.sequence += 1
        return dict(self.image, session_id=self.session, sequence=self.sequence, timestamp_ns=time.time_ns(),
                    monotonic_ns=max(time.monotonic_ns(), after_ns + 1))

    def observe(self, *, initial=False, saved=None, region=None, purpose="pour"):
        args = dict(purpose=purpose)
        if not initial:
            args["after_ns"] = time.monotonic_ns()
            if purpose == "grasp":
                args["scene_recheck"] = True
        if saved is not None:
            args["initial_kensui" if purpose == "pour" else "initial_tool"] = saved
        if region is not None:
            args["initial_region"] = region
        job = dict(run_id=self.run_id, mode="live", step=1 if initial else 4, profile="test", args=args)
        return kensui_observation.observe_kensui(job, self.stop, self.mount, self.geometry, initial=initial)

    def enable_teaching_plane(self):
        from kata.operator_observation import camera_mount
        from kata.tasks import TaskCatalog
        config = TaskCatalog(Path("/kata/library")).profile_config("sadocompletev2.2", "sadocomplete")
        (self.directory / "profiles/test.json").write_text(json.dumps(config))
        self.geometry = modules.read(Path("/kata/library/cup-grasp-d435.json"))
        self.mount = camera_mount(self.geometry, Path("/reference"))
        intr = dict(width=1280, height=720, fx=916.14, fy=914.60, ppx=662.22, ppy=368.09)
        self.image = dict(width=1280, height=720,
                          calibration=dict(recorded_depth_alignment="color", color_intrinsics=intr))
        return config

    def log(self):
        return [row["event"] for row in modules.kensui_history(self.directory)]

    def test_current_detection_wins_over_initial(self):
        first = self.observe(initial=True)["outputs"]["initial_kensui"]
        self.detector.side_effect = [NoTarget("候補0件"), NoTarget("候補0件"), (np.array([.33, .40, -.37]), {})]
        chosen = self.observe(saved=first)
        self.assertEqual(chosen["selection"], "redetected")
        self.assertEqual(chosen["xyz_m"], [.33, .40, -.37])
        self.assertGreater(chosen["monotonic_ns"], first["monotonic_ns"])
        self.assertEqual(self.log()[-4:], ["started", "miss", "miss", "redetected"])
        self.box.assert_not_called()
        self.assertFalse((self.directory / "skill-calls.jsonl").exists())

    def test_v22_keeps_the_raw_depth_and_uses_the_selected_teachings_rim_height(self):
        from kata import taught
        from kata.tasks import TaskCatalog
        config = TaskCatalog(Path("/kata/library")).profile_config("sadocompletev2.2", "sadocomplete")
        (self.directory / "profiles/test.json").write_text(json.dumps(config))
        geometry = dict(planning={}, ee_frame=config["ee_frame"])
        raw = [.32, .40, -.333]
        self.detector.return_value = (np.array(raw), {})
        for purpose, section in zip(("pour", "grasp"), config["recorded_sections"], strict=True):
            expected = taught.kensui_pour_reference(config, section, pickup=purpose == "grasp")
            start = dict(run_id=self.run_id, mode="live", step=1, profile="test", args=dict(purpose=purpose))
            shot = kensui_observation.observe_kensui(start, self.stop, None, geometry, initial=True)["outputs"]["initial_kensui"]
            with self.subTest(purpose=purpose):
                self.assertEqual(shot["xyz_m"], [*raw[:2], expected[2]])
                self.assertEqual(shot["measured_xyz_m"], raw)
                self.assertEqual(shot["height_source"], "teaching")
                latest = modules.kensui_history(self.directory)[-1]
                self.assertEqual((latest["xyz_m"], latest["measured_xyz_m"]), (shot["xyz_m"], raw))

    def test_grasp_recheck_reports_qwen_progress_and_uses_new_depth(self):
        from kata.tasks import TaskRunner
        runner = TaskRunner(Path("/kata/library"), self.directory.parent, "live", None)
        runner.current = dict(state="running", run_id=self.run_id, step=4)
        first = self.observe(initial=True)["outputs"]["initial_kensui"]
        def box(*_):
            self.assertEqual(self.log()[-4:], ["miss", "miss", "miss", "qwen_started"])
            call = json.loads((self.directory / "skill-calls.jsonl").read_text())
            self.assertEqual((call["step"], call["event"], call["service"], call["purpose"]),
                             (4, "call", "qwen-model", "D435画像で把持前の建水の位置を探す"))
            waiting = runner.status()["qwen_recognition"]
            self.assertIn("【VLM呼び出し中】", waiting["message"])
            self.assertEqual(waiting["subject"], "把持前の建水")
            other = dict(run_id=self.run_id, step=4, mode="live")
            modules.log_recognition(other, "bowl", "recheck", "redetected", "茶碗の中心を確認しました")
            self.assertEqual(runner.status()["qwen_recognition"], waiting)
            for key, value in (("state", "stopping"), ("state", "error"), ("step", 5)):
                with patch.dict(runner.current, {key: value}):
                    self.assertNotIn("qwen_recognition", runner.status())
            with patch.dict(runner.current, step=3, preflight=dict(state="checking", step=4)):
                self.assertEqual(runner.status()["qwen_recognition"], waiting)
            return [10, 30, 100, 120]
        self.box.side_effect = box
        self.detector.side_effect = [NoTarget("縁が隠れています")] * 3 + [
            (np.array([.328, .40, -.37]), {}), (np.array([.33, .40, -.37]), {})]
        chosen = self.observe(saved=first, purpose="grasp")
        self.assertEqual(chosen["selection"], "redetected")
        self.assertEqual(chosen["xyz_m"], [.33, .40, -.37])
        self.assertEqual(self.log()[-2:], ["qwen_region", "redetected"])
        call, returned = map(json.loads, (self.directory / "skill-calls.jsonl").read_text().splitlines())
        self.assertEqual((returned["id"], returned["event"]), (call["id"], "return"))
        self.assertNotIn("qwen_recognition", runner.status())
        self.assertEqual(chosen["quality"]["qwen_recovery"]["depth_sequence"], chosen["sequence"])
        self.assertEqual(self.detector.call_args.kwargs["box"], [10, 30, 100, 120])

    def test_pour_uses_the_original_position_after_three_d435_misses_without_qwen(self):
        first = self.observe(initial=True)["outputs"]["initial_kensui"]
        self.detector.side_effect = NoTarget("候補0件")
        chosen = self.observe(saved=first)
        self.assertEqual(chosen, dict(first, selection="initial_fallback", recheck=chosen["recheck"]))
        self.assertGreater(chosen["recheck"]["monotonic_ns"], first["monotonic_ns"])
        self.assertEqual(chosen["recheck"]["sequence"], first["sequence"] + 3)
        self.assertEqual(self.log()[-5:], ["started", "miss", "miss", "miss", "initial_fallback"])
        self.box.assert_not_called()
        self.assertFalse(self.stop.is_set())

    def test_grasp_recheck_uses_start_after_qwen_misses_and_camera_refreshes(self):
        first = self.observe(initial=True, purpose="grasp")["outputs"]["initial_kensui"]
        self.detector.side_effect = NoTarget("候補0件")
        self.box.side_effect = NoTarget("対象なし")
        chosen = self.observe(saved=first, purpose="grasp")
        self.box.assert_called_once()
        self.assertEqual(self.log()[-2:], ["qwen_miss", "initial_fallback"])
        failure = json.loads((self.directory / "skill-calls.jsonl").read_text().splitlines()[-1])
        self.assertEqual((failure["event"], failure["error"]["message"]), ("error", "対象なし"))
        self.assertEqual(chosen, dict(first, selection="initial_fallback", recheck=chosen["recheck"]))
        self.assertGreater(chosen["recheck"]["sequence"], first["sequence"] + 3)

    def test_startup_qwen_box_survives_depth_misses_and_reaches_pour(self):
        config = self.enable_teaching_plane()
        self.detector.side_effect = NoTarget("縁を深度で確認できません")
        self.box.return_value = [17, 366, 249, 603]
        start = self.observe(initial=True)
        original = start["outputs"]["initial_kensui"]
        region = start["region"]
        self.assertEqual(original["source"], "fixed_rgb_plane")
        self.assertEqual(original["height_source"], "teaching")
        self.assertEqual(original["quality"]["startup_region"], region)
        self.assertNotIn("measured_xyz_m", original)
        np.testing.assert_allclose(original["xyz_m"], [.3100, .3963, -.36837], atol=.001)
        self.box.assert_called_once()
        self.box.reset_mock()
        for saved in (original, None):
            after = time.monotonic_ns()
            result = self.observe(saved=saved, region=region)
            self.assertEqual(result, dict(original, selection="initial_fallback", recheck=result["recheck"]))
            taught.confirm_kensui_fallback(config, self.run_id, saved, region, result, after)
            self.assertEqual(self.log()[-1], "initial_fallback")
            with self.assertRaises(ObservationUnavailable):
                taught.confirm_kensui_fallback(config, self.run_id, None, dict(region, box_px=[21, 263, 319, 435]), result, after)
        self.detector.side_effect = None
        chosen = self.observe(saved=original, region=region)
        self.assertEqual((chosen["selection"], chosen["source"]), ("redetected", "fixed_depth"))
        self.assertEqual(chosen["xyz_m"][:2], [.32, .40])
        self.box.assert_not_called()
        self.assertFalse(self.stop.is_set())

    def test_region_only_fallback_requires_original_run_camera_time_and_plausible_bowl(self):
        self.enable_teaching_plane()
        self.detector.side_effect = NoTarget("候補0件")
        self.box.return_value = [17, 366, 249, 603]
        region = self.observe(initial=True)["region"]
        for change in (dict(run_id=str(uuid4())), dict(session_id="other"), dict(monotonic_ns=time.monotonic_ns()+10**10),
                       dict(image_size_px=[640,480]), dict(box_px=[10,10,12,12])):
            with self.subTest(change=change), self.assertRaises(ObservationUnavailable):
                self.observe(region=dict(region, **change))
        self.assertNotIn("initial_fallback", self.log())

    def test_missed_start_allows_later_detection_but_missing_both_stops(self):
        self.detector.side_effect = NoTarget("候補0件")
        self.box.side_effect = NoTarget("対象なし")
        self.assertEqual(self.observe(initial=True)["outputs"], {})
        self.assertFalse(self.stop.is_set())
        self.box.reset_mock()
        self.detector.side_effect = None
        self.assertEqual(self.observe()["selection"], "redetected")
        self.detector.side_effect = NoTarget("候補0件")
        with self.assertRaisesRegex(TargetNotDetected, "開始時の建水の位置がなく、湯捨て直前のD435") as caught:
            self.observe()
        self.assertEqual(caught.exception.attempts, 3)
        self.box.assert_not_called()
        self.assertEqual(self.log()[-1], "unavailable")
        self.assertTrue(self.stop.is_set())

    def test_camera_restart_or_foreign_run_invalidates_fallback(self):
        first = self.observe(initial=True)["outputs"]["initial_kensui"]
        self.detector.side_effect = NoTarget("候補0件")
        for saved in (dict(first, run_id=str(uuid4())), dict(first, session_id="previous-camera")):
            with self.subTest(saved=saved), self.assertRaises(ObservationUnavailable):
                self.observe(saved=saved)
        self.assertNotIn("initial_fallback", self.log())
        self.box.assert_not_called()

    def test_cancellation_or_sensor_fault_during_grasp_qwen_cannot_select_start(self):
        first = self.observe(initial=True)["outputs"]["initial_kensui"]
        self.detector.side_effect = NoTarget("候補0件")
        self.box.side_effect = lambda *_: self.stop.set()
        with self.assertRaises(InterruptedError):
            self.observe(saved=first, purpose="grasp")
        self.stop = RunSignal()
        self.box.side_effect = ObservationUnavailable("sensor unavailable")
        with self.assertRaises(ObservationUnavailable):
            self.observe(saved=first, purpose="grasp")
        self.assertNotIn("initial_fallback", self.log())
        events = list(map(json.loads, (self.directory / "skill-calls.jsonl").read_text().splitlines()))
        self.assertEqual([e["event"] for e in events], ["call", "interrupted", "call", "error"])
        self.assertNotEqual(events[0]["id"], events[2]["id"])

    def test_cancelled_or_unavailable_pour_observation_cannot_select_start(self):
        first = self.observe(initial=True)["outputs"]["initial_kensui"]
        def cancel_on_last_frame(frame, **kwargs):
            if frame["sequence"] == first["sequence"] + 3:
                self.stop.set()
            raise NoTarget("候補0件")
        self.detector.side_effect = cancel_on_last_frame
        with self.assertRaises(InterruptedError):
            self.observe(saved=first)
        self.stop = RunSignal()
        self.detector.side_effect = ObservationUnavailable("sensor unavailable")
        with self.assertRaises(ObservationUnavailable):
            self.observe(saved=first)
        self.assertNotIn("initial_fallback", self.log())
        self.box.assert_not_called()
