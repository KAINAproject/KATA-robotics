import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from kata import modules, taught, tool_recognition
from kata.detection import MotionCheckFailed, NoTarget, ObservationUnavailable, RunSignal, TargetNotDetected, find_target
from kata.skill_dialog import SkillJob


class InitialToolsTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(modules, "RUNS", root))
        self.enterContext(patch.object(modules, "MODE", "live"))
        self.job = dict(run_id=str(uuid4()), mode="live", profile="test", step=1)
        self.directory = root / self.job["run_id"]
        (self.directory / "profiles").mkdir(parents=True)
        (self.directory / "step-1").mkdir()
        self.config = dict(ee_frame="robot", detection_attempts=3, cameras=dict(d435="test", max_age_ms=300, wait_seconds=1))
        (self.directory / "profiles/test.json").write_text(json.dumps(self.config))
        self.stop = RunSignal()
        self.xyz = [.3, .1, -.4]
        self.sequence = 0
        self.session = "camera"
        self.visible_only = set()
        self.absent = set()
        self.service = Mock()
        for method in (self.service.grasp_object_depth, self.service.grasp_caddy, self.service.grasp_bowl):
            method.side_effect = self.measure
        camera = Mock()
        camera.d435_scene.side_effect = self.capture
        self.enterContext(patch.object(tool_recognition, "LiveCameras", return_value=camera))

    def capture(self, *, after_ns, **kwargs):
        self.sequence += 1
        return dict(session_id=self.session, monotonic_ns=max(monotonic_ns(), after_ns+1), sequence=self.sequence)

    def measure(self, job, stop, *, search):
        name = job["args"]["target"]
        target, side, landmark = taught.tool_identity(name)

        def acquire(cutoff):
            frame = self.capture(after_ns=cutoff)
            return frame["monotonic_ns"], frame

        def locate(frame):
            if target in self.visible_only | self.absent:
                raise NoTarget("深度の候補がありません")
            return self.xyz.copy()

        def recover(frame):
            search.log("qwen_started", "【VLM呼び出し中】画像の再認識結果を待っています")
            if target in self.visible_only:
                search.log("qwen_region", "画像内に見つかりました", box_px=[10, 20, 30, 50], **frame)
            raise NoTarget("候補に対応する深度がありません")

        frame, xyz = find_target("D435", 3, job["args"]["after_ns"], stop, acquire, locate,
                                 recover=recover, on_miss=search.miss, on_exhausted=search.exhausted)
        return dict(frame, target=target, side=side, landmark=landmark, frame="robot", xyz_m=xyz, quality={},
                    run_id=job["run_id"], source="fixed_depth", camera="d435")

    def start(self, names, move=None):
        def ask(operation, **args):
            self.assertEqual(operation, "clear-startup-view")
            self.assertIsNotNone(move, "All requested tools already have positions")
            view = args["view"]
            move(view)
            return dict(palm_xyz_m=[[.3,-.3,-.2],[.3,.4,-.2]], observed_ns=monotonic_ns())
        job = SkillJob(dict(self.job, args=dict(targets=names)), ask)
        return tool_recognition.observe_initial_tools(self.service, job, self.stop)

    def recheck(self, inputs, name):
        def ask(operation, **args):
            return tool_recognition.observe_one(self.service, dict(self.job, args=args), self.stop, name)
        return taught.observe_tool(SkillJob(dict(self.job, inputs=inputs), ask), self.config, name, monotonic_ns())

    def test_caddy_dp3_reuses_startup_lid_and_tray_but_requires_fresh_cloud(self):
        from kata.trajectory import chasen_live

        inputs = self.start(["caddy"])["outputs"]
        saved = inputs["initial_tools"]["caddy"]
        saved["quality"].update(table_plane=dict(normal=[0, 0, 1], plane_offset=.45),
                                tray_center_xyz_m=[.3, .05, -.45])
        saved["measured_xyz_m"] = [.3, .1, -.395]
        self.absent.add("caddy")
        after = monotonic_ns()
        cloud = {}

        def ask(operation, **args):
            if operation == "observe-grasp-caddy":
                self.assertTrue(args["scene_recheck"])
                self.assertEqual(args["initial_tool"], saved)
                return tool_recognition.observe_one(self.service, dict(self.job, args=dict(args, target="caddy")),
                                                    self.stop, "caddy")
            self.assertEqual(operation, "observe-caddy-cloud")
            self.assertEqual(args["center"], saved["measured_xyz_m"])
            self.assertEqual(args["session_id"], self.session)
            self.assertGreater(args["after_ns"], after)
            cloud.update(self.capture(after_ns=args["after_ns"]))
            return dict(cloud, points="")

        job = SkillJob(dict(self.job, inputs=inputs), ask)
        with (patch.object(chasen_live, "measured_at") as measured,
              patch.object(chasen_live, "utensil_crop", return_value=(None, None, None)),
              patch.object(chasen_live, "observe", return_value=(None, None, [500, 0]))):
            solver = Mock()
            solver.forward.return_value = [None, None]
            anchor, frame = chasen_live.initial(job, solver, after, "caddy", config=self.config)
        self.assertEqual(anchor["selection"], "initial_fallback")
        self.assertEqual(anchor["quality"]["tray_center_xyz_m"], [.3, .05, -.45])
        self.assertEqual(frame[0].tolist(), saved["measured_xyz_m"])
        self.assertEqual(anchor["monotonic_ns"], saved["monotonic_ns"])
        self.assertEqual(anchor["cloud_monotonic_ns"], cloud["monotonic_ns"])
        measured.assert_called_once_with(job, cloud["monotonic_ns"])

    def test_initial_search_moves_only_until_all_requested_tools_have_positions(self):
        self.visible_only.add("chakin")
        self.absent.add("chasen")
        def reveal(view):
            if view == 1:
                self.visible_only.clear()
            else:
                self.absent.clear()
        result = self.start(["right-cup", "chakin", "chasen", "caddy"], reveal)
        anchors = result["outputs"]["initial_tools"]
        self.assertEqual(set(anchors), {"bowl", "caddy", "chakin", "chasen"})
        self.assertEqual(result["visible_only"], [])
        self.assertEqual(result["missing"], [])
        saved = json.loads((self.directory / "step-1/initial-tools.json").read_text())
        self.assertEqual(saved["requested"], ["bowl", "chakin", "chasen", "caddy"])
        self.assertEqual(saved["regions"]["chakin"]["box_px"], [10, 20, 30, 50])
        first, second = saved["search_views"]
        self.assertEqual([first["targets"], second["targets"]], [["chakin","chasen"], ["chasen"]])
        self.assertLess(anchors["bowl"]["monotonic_ns"], first["observed_ns"])
        self.assertLess(first["observed_ns"], anchors["chakin"]["monotonic_ns"])
        self.assertLess(anchors["chakin"]["monotonic_ns"], second["observed_ns"])
        self.assertLess(second["observed_ns"], anchors["chasen"]["monotonic_ns"])
        self.assertEqual(self.service.grasp_bowl.call_count, 1)
        self.assertEqual(self.service.grasp_caddy.call_count, 1)
        self.assertFalse(self.stop.is_set())

    def test_initial_search_stops_at_start_even_when_qwen_found_boxes(self):
        self.visible_only.add("chakin")
        self.absent.add("chasen")
        moves = []
        with self.assertRaisesRegex(TargetNotDetected, "茶巾・茶筅.*退避2回") as failed:
            self.start(["right-cup", "chakin", "chasen"], moves.append)
        self.assertEqual(moves, [1, 2])
        self.assertEqual(failed.exception.attempts, 12)
        saved = json.loads((self.directory / "step-1/initial-tools.json").read_text())
        self.assertEqual(saved["visible_only"], ["chakin"])
        self.assertEqual(saved["missing"], ["chasen"])
        self.assertEqual(saved["reasons"], {k: "候補に対応する深度がありません" for k in ("chakin", "chasen")})
        self.assertIn("茶巾　画像内に候補はありますが、位置を確定できません。候補に対応する深度がありません", str(failed.exception))
        self.assertIn("茶筅　画像内で位置を特定できません。候補に対応する深度がありません", str(failed.exception))
        self.assertNotIn("茶碗", str(failed.exception))
        self.assertEqual(list(saved["observations"]), ["bowl"])
        self.assertEqual(modules.recognition_history(self.directory)[-1]["event"], "unavailable")

    def test_failed_observations_name_each_selected_tool_without_a_search_movement(self):
        self.service.grasp_caddy.side_effect = ObservationUnavailable("新しいD435画像を取得できません")
        self.absent.update(["chasen", "bowl"])
        with self.assertRaises(ObservationUnavailable) as failed:
            self.start(["caddy", "chasen"])
        message = str(failed.exception)
        self.assertIn("棗　D435の観測を使用できません。新しいD435画像を取得できません", message)
        self.assertIn("茶筅　画像内で位置を特定できません。候補に対応する深度がありません", message)
        self.assertNotIn("茶碗", message)
        self.service.grasp_bowl.assert_not_called()
        saved = modules.read(self.directory/"step-1/initial-tools.json")
        self.assertEqual(set(saved["reasons"]), {"caddy", "chasen"})
        self.assertEqual(saved["search_views"], [])

    def test_kensui_box_only_is_retried_with_a_new_frame_then_used(self):
        region = dict(box_px=[37,350,226,581], session_id=self.session)
        scan = self.enterContext(patch.object(tool_recognition, "observe_kensui"))
        def measure(job, stop, mount, geometry, *, initial, observations):
            self.assertTrue(initial)
            args = job["args"]
            self.assertEqual(args["purpose"], "pour")
            if args["after_ns"] == 0:
                return dict(outputs={}, region=region)
            self.assertEqual(args["initial_region"], region)
            frame = self.capture(after_ns=args["after_ns"])
            return dict(outputs=dict(initial_kensui=dict(frame, xyz_m=self.xyz, selection="initial")))
        scan.side_effect = measure
        moves = []
        result = self.start(["kensui"], moves.append)
        self.assertEqual(moves, [1])
        self.assertEqual(result["outputs"]["initial_tools"]["kensui"]["xyz_m"], self.xyz)

    def test_cancel_during_search_stops_before_the_next_capture(self):
        self.absent.add("chasen")
        with self.assertRaises(InterruptedError):
            self.start(["chasen"], lambda view: self.stop.set())
        self.assertEqual(self.service.grasp_object_depth.call_count, 1)

    def test_v22_can_reuse_an_occupied_bowl_center_without_a_rim(self):
        inputs = self.start(["left-cup"])["outputs"]
        saved = inputs["initial_tools"]["bowl"]
        self.assertNotIn("opening", saved["quality"])
        self.absent.add("bowl")
        def ask(operation, **args):
            self.assertEqual(operation, "observe-grasp-bowl")
            self.assertEqual(args["initial_tool"], saved)
            return tool_recognition.observe_one(self.service, dict(self.job, args=args), self.stop, "left-cup")
        config = dict(self.config, chasen_placement=dict(material="plastic", reference_bowl_center=dict(xyz_m=self.xyz)))
        shot = taught.observe_tool(SkillJob(dict(self.job, inputs=inputs), ask), config, "left-cup",
                                   monotonic_ns(), allow_contents=True)
        self.assertEqual(shot["selection"], "initial_fallback")
        self.assertEqual(shot["xyz_m"], saved["xyz_m"])

    def test_unreachable_later_action_blocks_even_the_first_camera_withdrawal(self):
        self.absent.add("chakin")
        actions = [dict(step=3, label="所作11")]
        def check(name, **args):
            self.assertEqual(name, "check-motion-plan")
            self.assertEqual(args["steps"], actions)
            self.assertEqual(args["search_view"], 1)
            self.assertEqual(set(args["observations"]["initial_tools"]), {"chasen"})
            return dict(state="failed", rows=[], message="所作11でIK未収束")
        job = SkillJob(dict(self.job, args=dict(targets=["chakin", "chasen"], preflight_steps=actions)), check)
        with self.assertRaisesRegex(MotionCheckFailed, "所作11"):
            tool_recognition.observe_initial_tools(self.service, job, self.stop)
        self.assertEqual(modules.read(self.directory/"motion-preflight.json")["state"], "failed")

    def test_redetection_wins_and_a_miss_can_reuse_the_original_same_session_pose(self):
        inputs = self.start(["chasen"])["outputs"]
        first = inputs["initial_tools"]["chasen"]
        self.xyz = [.31, .1, -.4]
        fresh = self.recheck(inputs, "chasen")
        self.assertEqual(fresh["selection"], "redetected")
        self.assertEqual(fresh["xyz_m"], self.xyz)
        self.visible_only.add("chasen")
        fallback = self.recheck(inputs, "chasen")
        self.assertEqual(fallback, dict(first, selection="initial_fallback", recheck=fallback["recheck"]))
        self.assertGreater(fallback["recheck"]["sequence"], fresh["sequence"])
        self.assertFalse(self.stop.is_set())
        self.session = "restarted-camera"
        with self.assertRaises(ObservationUnavailable):
            self.recheck(inputs, "chasen")
        self.session = "camera"
        with self.assertRaises(ObservationUnavailable):
            self.recheck(dict(initial_tools={"chasen":dict(first, run_id=str(uuid4()))}), "chasen")
        # A previously handled tool is absent from the executor's usable anchor dictionary.
        with self.assertRaises(TargetNotDetected):
            self.recheck(dict(initial_tools={}), "chasen")
