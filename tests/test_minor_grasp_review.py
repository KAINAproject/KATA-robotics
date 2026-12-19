import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.skill_dialog import SkillJob
from kata.trajectory import bowl_placement as bp, kettle_return, taught_replay
from kata.dispatch import SkillDispatcher
from kata.task_understanding import TaskUnderstanding, MODEL


class MinorGraspReview(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.switch = self.directory / "auto-recovery.json"
        (self.directory / "step-1").mkdir()
        self.switch.write_text("true")
        self.enterContext(patch.object(bp, "step_dir", return_value=self.directory))
        self.enterContext(patch.object(taught_replay, "step_dir", return_value=self.directory / "step-1"))
        self.motion = Mock()
        self.solver = Mock()
        self.solver.forward.side_effect = lambda x: np.array([np.eye(4) + np.outer([x,0,0,0], [0,0,0,1])])
        self.config = dict(execution=dict(command_hz=50), grasp_control=dict(
            prediction_translation_m=.001, settled_seconds=.04, settled_spread_m=.0005))

    def run_case(self, before=.0108, phase="chasen_grasp_align", label="茶筅把持", **kwargs):
        self.ask = Mock(side_effect=AssertionError("residual cannot trigger a visual review"))
        self.motion.job = SkillJob(dict(mode="live"), self.ask)
        samples = [] if before is None else [(before, i*20_000_000) for i in range(1, 5)]
        with patch.object(bp, "fresh_feedback", return_value=samples):
            return bp.confirm_recorded_palm(self.motion, self.config, self.solver, 0, np.eye(4),
                                            .010, phase, label, max_corrections=0, **kwargs)

    def test_qwen_selects_only_offered_grasp_directions(self):
        args = dict(side="left", target="建水", directions=["前","左"], views=dict(images=["wrist","front"]))
        job = dict(mode="live", args=args)
        with patch("kata.task_understanding.run_dir", return_value=self.directory), \
             patch("kata.task_understanding.request_json") as post:
            for direction, expected in (("前","前"), ("右","stop"), ("stop","stop")):
                post.return_value = dict(model=MODEL, done_reason="stop",
                    message=dict(content=json.dumps(dict(direction=direction, reason="縁の位置"))))
                answer = TaskUnderstanding().handle("classify-grasp-offset", job)
                self.assertEqual(answer["direction"], expected)
                body = post.call_args.args[2]
                self.assertEqual(body["messages"][1]["images"], ["front","wrist"])
                self.assertEqual(body["format"]["properties"]["direction"]["enum"], ["stop","前","左"])

    def test_visual_grip_only_moves_selected_fingers(self):
        for hand in (0, 1):
            start = np.arange(38, dtype=float)
            path = np.stack([start + i for i in range(8)])
            original = path.copy()
            fingers = slice(7+19*hand, 19+19*hand)
            taught_replay.hold_for_grip(path, start, hand, 4)
            np.testing.assert_allclose(path[:, fingers], original[:, fingers])
            np.testing.assert_allclose(np.ptp(np.delete(path[:5], fingers, axis=1), axis=0), 0.)
            np.testing.assert_allclose(path[-1], original[-1])

    def test_visual_adjustment_is_one_bounded_move_then_new_permission(self):
        directory = self.directory/"step-1"
        (self.directory/"auto-recovery.json").write_text("true")
        self.motion.last_receipt = dict(command=[0.]*38)
        solver = Mock()
        def forward(q):
            pose = np.eye(4)
            pose[:3, 3] = q[:3]
            return np.stack([pose, np.eye(4)])
        solver.forward.side_effect = forward
        solver.solve.side_effect = lambda goal, *a, **k: (np.r_[goal[:3, 3], np.zeros(35)], None)
        def ask(skill, **kw):
            if skill == "observe-recovery-views":
                return dict(front_ns=kw["after_ns"]+1, wrist_ns=kw["after_ns"]+2, images=["a", "b"])
            self.assertEqual(skill, "classify-grasp-offset")
            if "directions" in kw:
                self.assertEqual(kw["directions"], ["前"])
                return dict(direction=direction, reason="前へ")
            return dict(approved=approved)
        job = SkillJob(dict(mode="live", step=1, run_id="test"), ask)
        moved = np.r_[.003, np.zeros(37)]
        def call():
            return taught_replay.adjust_grip_once(job, self.motion, self.config, solver, 0, "茶筅",
                                                  np.eye(4), 1, [.02,0,0])
        with patch.object(taught_replay, "step_dir", return_value=directory), \
             patch.object(taught_replay, "held_after_review", side_effect=[(np.zeros(38), 10), (np.zeros(38), 12), (moved, 999)]), \
             patch.object(kettle_return, "fresh_feedback", return_value=[(moved,i*20000000) for i in range(1,5)]):
            direction = "左"
            with self.assertRaises(GraspNotConverged):
                call()
            self.motion.segment.assert_not_called()
            direction, approved = "前", False
            with self.assertRaises(GraspNotConverged):
                call()
            self.motion.segment.assert_called_once()
            self.motion.segment.reset_mock()
            approved = True
            self.assertEqual(call()[1], 999)
            self.motion.segment.assert_called_once()
            rows = self.motion.segment.call_args.args[1]
            np.testing.assert_allclose(rows[:,1:], 0.)
            self.assertLessEqual(np.max(rows[:,0]), .003)

    def test_stationary_offsets_do_not_require_recovery_or_review(self):
        for phase in ("chasen_grasp_align", "kettle_grasp_align", "kensui_grasp_align",
                      "caddy_grasp_align", "caddy_lower", "kensui_pour_align"):
            for enabled in (False, True):
                self.switch.write_text(json.dumps(enabled))
                for position in (.009, .010, .0108, .021, .06):
                    with self.subTest(phase=phase, enabled=enabled, position=position):
                        result = self.run_case(position, phase=phase)
                        self.assertTrue(result["stationary"])
                        self.assertEqual(result["warning"], position > .010)
                        self.assertEqual(result["position_error_m"], position)
                        self.assertEqual(result["position_tolerance_m"], .010)
                        self.ask.assert_not_called()
                with self.assertRaises(ObservationUnavailable):
                    self.run_case(None, phase=phase)
        self.motion.segment.assert_not_called()

    def test_position_and_rotation_warnings_are_separate(self):
        from scipy.spatial.transform import Rotation
        pose = np.eye(4)
        pose[:3,:3] = Rotation.from_rotvec([.2, 0, 0]).as_matrix()
        self.solver.forward.side_effect = lambda q: np.array([pose])
        with self.assertLogs(level="WARNING") as logs:
            result = self.run_case(0., angle_tolerance=.1)
        self.assertTrue(result["warning"])
        self.assertEqual(result["position_error_m"], 0.)
        self.assertIn("姿勢差", logs.output[0])
        self.ask.assert_not_called()

    def test_dispatch_only_replaces_matching_unused_approval_once(self):
        dispatcher = SkillDispatcher(Path("/kata/library"))
        job = dict(step=1, profile="sadocomplete")
        (self.directory/"state.json").write_text('{"step":1}')
        def assess(*args, grasp_review, **kw):
            stamp = grasp_review["observed_ns"]
            return dict(decision="can_continue", grasp_review=grasp_review, camera_stamp_ns=stamp+1, wrist_ns=stamp+2)
        def check(review):
            return dispatcher.review_checkpoint(job, "静止", "把持", review)["decision"]
        first = dict(side="left", target="茶碗", next_action="把持", observed_ns=10)
        second = dict(first, observed_ns=20, previous_ns=10)
        with patch("kata.dispatch.run_dir", return_value=self.directory), patch("kata.dispatch.alive", return_value=True), \
                patch.object(dispatcher, "assess_failure", side_effect=assess) as ask:
            self.assertEqual(check(first), "can_continue")
            for invalid in (first, dict(second, side="right"), dict(second, observed_ns=12), dict(second, previous_ns=9)):
                self.assertEqual(check(invalid), "human_check")
            self.assertEqual(check(second), "can_continue")
            self.assertEqual(check(dict(second, previous_ns=20, observed_ns=30)), "human_check")
            self.assertEqual(ask.call_count, 2)
            from kata.grasp_geometry import CUP_CLOSURE_ACTION
            closure = dict(first, next_action=CUP_CLOSURE_ACTION, observed_ns=40)
            self.assertEqual(check(closure), "human_check")
            first["next_action"] = "指を閉じて把持"
            (self.directory/"step-1"/"qwen-readiness.json").unlink()
            self.assertEqual(check(first), "can_continue")
            self.assertEqual(check(dict(closure, side="right")), "human_check")
            self.assertEqual(check(closure), "can_continue")
            self.assertEqual(check(closure), "human_check")

    def test_no_visual_approval_for_offset_at_kettle_release(self):
        solver = Mock()
        solver.forward.return_value = np.stack([np.eye(4)]*2)
        cfg = dict(self.config, kettle_return=dict(position_tolerance_m=.01, rotation_tolerance_rad=.1))
        readings = [(np.zeros(38), i*20_000_000) for i in range(1, 5)]
        with patch.object(kettle_return, "fresh_feedback", return_value=readings):
            sample = kettle_return.measured_placement(self.motion, solver, cfg, np.eye(4),
                                                       np.array([.03, 0, 0]), np.zeros(3), 0.)
        self.assertTrue(sample["ready"])
        self.assertTrue(sample["warning"])
        self.assertEqual(sample["stamp"], 60_000_000)

    def test_stopped_run_does_not_prompt_for_reset(self):
        job = dict(args=dict(evidence=dict(task="sadocompletev3.1", current_actions=["右手で茶碗を掴む"],
                                            failure="接近が止まった", resume_checkpoint=None), jpeg="front"))
        answer = dict(decision="human_check", observation="茶碗が見える", reason="指先が隠れている", next_check="指先を確認")
        with patch("kata.task_understanding.run_dir", return_value=self.directory), \
             patch("kata.task_understanding.request_json", return_value=dict(model=MODEL, done_reason="stop",
                   message=dict(content=json.dumps(answer)))) as post:
            TaskUnderstanding().handle("assess-task-readiness", job)
        body = post.call_args.args[2]
        self.assertNotIn("resume_checkpoint", json.dumps(body["messages"]))
        self.assertNotIn("can_continue", body["format"]["properties"]["decision"]["enum"])

    def test_qwen_may_only_select_an_available_correction(self):
        args = dict(views=dict(images=["wrist", "front"], front_ns=8, wrist_ns=9),
                    direction="上", observed_ns=7, corrections=0)
        job = dict(mode="live", args=args)
        answer = dict(action="correct_p", reason="茶碗の縁より指が低い")
        with patch("kata.task_understanding.run_dir", return_value=self.directory), \
             patch("kata.task_understanding.QwenTrace.for_job"), \
             patch("kata.task_understanding.request_json", return_value=dict(model=MODEL, done_reason="stop",
                   message=dict(content=json.dumps(answer)))) as post:
            select = lambda: TaskUnderstanding().handle("select-right-cup-grasp", job)
            self.assertEqual(select(), answer)
            self.assertEqual(post.call_args.args[2]["messages"][1]["images"], ["front", "wrist"])
            args["direction"] = None
            with self.assertRaises(ValueError):
                select()
            args["observed_ns"] = 8
            with self.assertRaises(ValueError):
                select()
            self.assertEqual(post.call_count, 2)

    def test_bowl_handoff_uses_first_stationary_window_without_review(self):
        from kata.trajectory import chasen_live
        config = dict(self.config, right_cup_dp3=dict(mode="live", closure_tolerance_m=.015,
                      grip_sha256="grip", grip_speed_rad_s=2, grip_release_frame=10, grip_rejoin_frame=20))
        config["grasp_control"]["settled_radius_m"] = .01
        job = SkillJob(dict(mode="live"), Mock(side_effect=AssertionError("unexpected review")))
        self.motion.last_receipt = dict(command=[0.]*38)
        samples = [(.021, i*20_000_000) for i in range(1, 5)]
        with (patch.object(chasen_live, "bowl_reach", return_value=(np.zeros(3), np.zeros((1024, 3)))),
              patch.object(kettle_return, "fresh_feedback", return_value=samples),
              patch.object(chasen_live, "bowl_closure") as closure,
              patch.object(taught_replay.bowl_grip, "close") as close, self.assertLogs(level="WARNING")):
            taught_replay.play_bowl_approach(job, config, self.motion, self.solver, "right-cup", {}, [], [], 0, None, {})
        self.assertEqual(closure.call_args.args[-1], 60_000_000)
        close.assert_called_once()
        self.motion.segment.assert_not_called()

    def test_grasp_permission_excludes_later_placement(self):
        review = dict(side="right", target="茶巾", next_action="腕を動かさず今の位置で指を閉じて把持")
        evidence = dict(grasp_review=review, resume_checkpoint="把持", next_actions=["茶碗へ置く"])
        job = dict(args=dict(evidence=evidence, images=["wrist","front"]))
        with patch("kata.task_understanding.run_dir", return_value=self.directory), \
             patch("kata.task_understanding.request_json") as post:
            for state, expected in (("already_held","can_continue"), ("ready_to_close","can_continue"),
                                    ("misaligned","needs_adjustment"), ("unsafe_or_unclear","human_check")):
                answer = dict(grasp_state=state, observation="右手と茶巾の位置")
                post.return_value = dict(model=MODEL, done_reason="stop", message=dict(content=json.dumps(answer)))
                result = TaskUnderstanding().handle("assess-task-readiness", job)
                self.assertEqual(result["decision"], expected)
                self.assertNotIn("茶碗へ置く", post.call_args.args[2]["messages"][1]["content"])
                offset = dict(args=dict(**review, views=dict(images=["wrist","front"])))
                result = TaskUnderstanding().handle("classify-grasp-offset", offset)
                self.assertEqual(result["approved"], expected == "can_continue")
            evidence["grasp_review"] = dict(review, next_action="茶碗の中に茶巾を放す")
            post.return_value = dict(model=MODEL, done_reason="stop", message=dict(content=json.dumps(
                dict(decision="human_check", observation="茶巾を保持中", reason="縁に干渉", next_check="高さ確認"))))
            self.assertEqual(TaskUnderstanding().handle("assess-task-readiness", job)["decision"], "human_check")

    def test_dispatch_and_model_receive_both_views_and_task(self):
        dispatcher = SkillDispatcher(Path("/kata/library"))
        service = TaskUnderstanding()
        review = dict(side="right", observed_ns=5, target="茶筅把持", next_action="指を閉じる", position_error_m=.023)
        def invoke(name, job):
            if name == "observe-recovery-views":
                self.assertEqual(job["args"], dict(side="right", after_ns=5))
                return dict(images=["wrist", "front"], front_ns=7, wrist_ns=6)
            return service.handle(name, job)
        answer = dict(grasp_state="ready_to_close", observation="指の間に茶筅")
        with patch.object(dispatcher, "invoke", invoke), patch("kata.task_understanding.run_dir", return_value=self.directory), \
             patch("kata.task_understanding.request_json", return_value=dict(model=MODEL, done_reason="stop",
                   message=dict(content=json.dumps(answer)))) as post:
            result = dispatcher.assess_failure(self.directory, dict(task="test", action="start", step=1,
                next_actions=["茶筅を持ち上げる"]), "test", "位置差", checkpoint="把持", grasp_review=review)
        self.assertEqual(result["decision"], "can_continue")
        message = post.call_args.args[2]["messages"][1]
        self.assertEqual(message["images"], ["front", "wrist"])
        self.assertNotIn("茶筅を持ち上げる", message["content"])
        self.assertIn("指を閉じる", message["content"])
        self.assertNotIn("position_error_m", message["content"])
        self.assertNotIn("0.023", message["content"])
        self.assertEqual(service.handle("assess-task-readiness", dict(args=dict(
            evidence=dict(grasp_review=review, resume_checkpoint="把持"), images=["wrist"])))["decision"], "human_check")
