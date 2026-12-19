"""Exercise the boundaries between held motion, Qwen review and fresh measurements."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np
from policies.reference_replay.pinocchio_ik import IKError, IKPathError

from kata import dispatch, modules, task_understanding
from kata.detection import GraspNotConverged, ObservationUnavailable, RunSignal
from kata.kettle_dp3 import HandleNotDetected
from kata.motion_client import RemoteMotion
from kata.skill_dialog import SkillJob
from kata.trajectory import chasen_live, kensui_pour, kettle_carry, kettle_return, recovery, taught_replay


class MeasurementReviewTest(TestCase):
    def setUp(self):
        self.ask = Mock(return_value=dict(decision="can_continue"))
        self.job = SkillJob(dict(mode="live", run_id="test", step=1, profile="sadocomplete"), self.ask)
        self.motion = Mock(last_receipt=dict(sent_ns=10, command=[0.]*38))
        self.enterContext(patch.object(recovery, "monotonic_ns", return_value=100))
        self.warn = self.enterContext(patch.object(recovery, "warn"))

    def test_review_limit_is_per_measurement_and_a_denial_is_final(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        (directory/"step-1").mkdir()
        modules.write(directory/"state.json", dict(step=1, state="running", mode="live"))
        dispatcher = dispatch.SkillDispatcher(Path("/kata/library"))
        self.enterContext(patch.object(dispatch, "run_dir", return_value=directory))
        self.enterContext(patch.object(dispatch, "alive", return_value=True))
        assess = self.enterContext(patch.object(dispatcher, "assess_failure", side_effect=[
            dict(decision="can_continue"), dict(decision="can_continue"), dict(decision="needs_adjustment")]))

        def decide(code):
            return dispatcher.review_checkpoint(self.job, "欠測", "再計測", recheck_id=code)["decision"]

        for code in ("B02", "B04"):
            self.assertEqual(decide(code), "can_continue")
            self.assertEqual(decide(code), "human_check")
        self.assertEqual(decide("B02"), "human_check")
        self.assertEqual(decide("B06"), "needs_adjustment")
        self.assertEqual(decide("B11"), "human_check")
        with self.assertRaises(ValueError):
            decide("D15")
        self.assertEqual(assess.call_count, 3)
        log = modules.read(directory/"step-1/qwen-readiness.json")
        self.assertEqual(log["reviewed_measurements"], ["B02", "B04", "B06"])

    def test_dialog_routes_the_current_image_to_qwen_once_per_gate(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        (directory/"step-1").mkdir()
        modules.write(directory/"state.json", dict(step=1, state="running", mode="live", task="tea", action="start"))
        dispatcher = dispatch.SkillDispatcher(Path("/kata/library"))
        for module in (dispatch, task_understanding):
            self.enterContext(patch.object(module, "run_dir", return_value=directory))
        self.enterContext(patch.object(dispatch, "alive", return_value=True))
        calls = []

        def service(method, url, request, **kwargs):
            operation = request["operation"]
            calls.append(operation)
            if operation == "current-d435":
                return dict(jpeg="current-image", stamp_ns=80)
            self.assertEqual(operation, "assess-task-readiness")
            return task_understanding.TaskUnderstanding().handle(operation, request)

        def dialog(url, route, request, dependency, *_):
            job = SkillJob(request, lambda name, **args: dependency(name, args))
            failure = ObservationUnavailable("手と茶碗の点群がありません")
            self.assertEqual(recovery.recheck(job, "B10", "握り込み", failure, self.motion), 100)
            with self.assertRaises(ObservationUnavailable):
                recovery.recheck(job, "B10", "握り込み", failure, self.motion)
            return {}

        answer = dict(decision="can_continue", observation="茶碗あり", reason="再計測可能", next_check="点群")
        response = dict(model=task_understanding.MODEL, done_reason="stop", message=dict(content=json.dumps(answer)))
        with (patch.object(dispatch, "drive", side_effect=dialog), patch.object(dispatch, "request_json", side_effect=service),
              patch.object(task_understanding, "request_json", return_value=response) as qwen):
            dispatcher.invoke("replay-taught-section", self.job, root=True)
        self.assertEqual(calls, ["current-d435", "assess-task-readiness"])
        qwen.assert_called_once()
        image = qwen.call_args.args[2]["messages"][1]
        self.assertEqual(image["images"], ["current-image"])
        self.assertIn("B10", json.loads(image["content"])["再計測の内容"])

    def test_denial_or_second_failure_never_repeats_the_review(self):
        for decision in ("needs_adjustment", "human_check", "can_continue"):
            self.ask.reset_mock()
            self.ask.return_value = dict(decision=decision)
            read = Mock(side_effect=ObservationUnavailable("欠測"))
            with self.subTest(decision=decision), self.assertRaises(ObservationUnavailable):
                recovery.read_again(self.job, "B06", "手", read, motion=self.motion)
            self.assertEqual(read.call_args_list, [call(0), call(100)] if decision == "can_continue" else [call(0)])
            self.ask.assert_called_once()
        self.motion.segment.assert_not_called()

    def test_no_review_for_recorded_mode_rehearsal_or_cancellation(self):
        for mode, rehearsal in (("recorded", False), ("live", True)):
            self.job["mode"] = mode
            self.job.uses_startup_scene = rehearsal
            with self.assertRaises(ObservationUnavailable):
                recovery.recheck(self.job, "K01", "建水", ObservationUnavailable("欠測"), self.motion)
        self.ask.assert_not_called()
        self.job.uses_startup_scene = False
        self.motion.check.side_effect = [None, InterruptedError()]
        read = Mock(side_effect=ObservationUnavailable("欠測"))
        with self.assertRaises(InterruptedError):
            recovery.read_again(self.job, "K01", "建水", read, motion=self.motion)
        read.assert_called_once_with(0)

    def test_bowl_height_replaces_the_entire_anchor_before_motion(self):
        rule = dict(mode="live", table_xy="cup_pose", height_edges_m=[.029,.04,.06,.076],
                    finger_recordings=[dict(cup_type=1)])
        def anchor(height):
            return dict(xyz_m=[height, 0., 0.], quality=dict(right_cup=dict(bounds=[[0.,0.,0.],[.1,.1,height]])))
        new = anchor(.068)
        with patch.object(taught_replay, "observe_bowl", side_effect=[anchor(.11), new]) as observe:
            result = taught_replay.observe_grasp_bowl(self.job, dict(right_cup_dp3=rule), {}, "right-cup", self.motion)
        self.assertIs(result, new)
        self.assertEqual(self.ask.call_args.kwargs["recheck_id"], "B02")
        self.assertEqual(observe.call_args.kwargs["after_ns"], 100)
        self.motion.segment.assert_not_called()

    def test_grip_requires_a_new_stationary_window_after_review(self):
        rule = dict(mode="live", table_xy="cup_pose", closure_tolerance_m=.01, grip_speed_rad_s=1.,
                    grip_release_frame=10, grip_rejoin_frame=11)
        cfg = dict(left_cup_dp3=rule, execution={})
        grip = np.zeros((2, 12))
        for code in ("B09", "B10", "B11"):
            failure = None if code == "B11" else chasen_live.BowlClosureObservation(code, "点群を取得できません")
            with (self.subTest(code=code), patch.object(taught_replay.bowl_grip, "recording", return_value={"duration_s":1}),
                  patch.object(taught_replay.catchreal_fingers, "finger_commands", return_value=grip),
                  patch.object(taught_replay.bowl_grip, "open_for_approach"),
                  patch.object(chasen_live, "bowl_reach", return_value=(np.zeros(3), np.zeros((1024, 3)))),
                  patch.object(taught_replay, "wait_for_grasp", return_value=(np.zeros(38), 30)),
                  patch.object(chasen_live, "bowl_closure", side_effect=[failure, grip]) as closure,
                  patch.object(chasen_live, "stationary_feedback", return_value=(np.zeros(38), 150)) as still,
                  patch.object(taught_replay.bowl_grip, "close") as close):
                taught_replay.play_bowl_approach(self.job, cfg, self.motion, Mock(), "left-cup", {},
                                                None, None, 0, None, {})
                self.assertEqual(self.ask.call_args.kwargs["recheck_id"], code)
                self.assertEqual(still.call_args.kwargs["after"], 100)
                self.assertEqual([c.args[7] for c in closure.call_args_list], [30, 150])
                close.assert_called_once()
        self.motion.segment.assert_not_called()

    def test_handle_and_pickup_require_newer_samples(self):
        with patch.object(chasen_live, "_initial", side_effect=[HandleNotDetected("取っ手"), "new"]) as cloud:
            self.assertEqual(chasen_live.initial(self.job, None, 10, "kettle", config={}, motion=self.motion), "new")
        self.assertEqual(cloud.call_args.args[2], 100)
        self.assertEqual(self.ask.call_args.kwargs["recheck_id"], "Y01")
        with patch.object(kettle_return, "fresh_feedback", side_effect=[iter([]), iter([([0.]*38, 101)])]) as samples:
            self.assertEqual(kettle_return.pickup_sample(self.job, dict(execution={}), self.motion, 10)[1], 101)
        self.assertEqual([c.kwargs["after"] for c in samples.call_args_list], [10, 100])
        self.assertEqual(self.ask.call_args.kwargs["recheck_id"], "Y02")

    def test_height_retries_missing_samples_only(self):
        motion = RemoteMotion(self.job, RunSignal())
        motion.last_receipt = self.motion.last_receipt
        for module, code in ((kettle_carry, "Y03"), (kensui_pour, "K02")):
            self.ask.reset_mock()
            with self.subTest(code=code), patch.object(module, "_height_window", side_effect=[
                    recovery.MissingSample("欠測"), (.1, 101), ObservationUnavailable("関節実測が不正")]) as window:
                self.assertEqual(module.height_sample(motion, {}, None, settle=True), (.1, 101))
                self.assertEqual(window.call_args.args[-1], 100)
                with self.assertRaisesRegex(ObservationUnavailable, "不正"):
                    module.height_sample(motion, {}, None, settle=True)
                self.ask.assert_called_once()
                self.assertEqual(self.ask.call_args.kwargs["recheck_id"], code)


class ReplanningTest(TestCase):
    def test_pour_recalculates_only_a_precision_failure_and_retimes_it(self):
        motion, strict = Mock(), Mock()
        error = IKError("residual", position_m=.0006, rotation_rad=.001, tolerances=(.0003, .001))
        rows = np.zeros((2, 38))
        rows[1, 20] = .1
        clock = np.array([0., .01])
        config = dict(ik={}, execution=dict(max_speed_rad_s=None), utensil_feedback=dict(joint_speed_rad_s=.5))
        plan = Mock(side_effect=[IKPathError([(1, error)]), (rows, "solved")])
        with patch.object(kensui_pour, "TablePinocchioIK") as solver, self.assertLogs() as log:
            result, times, report = kensui_pour.plan_pour_section(motion, config, strict, True, clock, plan)
        self.assertIs(result, rows)
        self.assertEqual(report, "solved")
        self.assertIn("K04", log.output[-1])
        self.assertEqual(plan.call_args_list, [call(strict, .0003, 1e-5), call(solver.return_value, None, None)])
        self.assertAlmostEqual(times[-1], .2)
        motion.segment.assert_not_called()
        for error in (IKError("command range"), IKError("invalid", position_m=np.nan, rotation_rad=0., tolerances=(.0003,.001))):
            plan = Mock(side_effect=IKPathError([(1, error)]))
            with self.assertRaises(IKPathError):
                kensui_pour.plan_pour_section(motion, config, strict, True, clock, plan)
            plan.assert_called_once()

    def test_repaired_reach_and_rejoin_keep_height_and_speed_limits(self):
        solver, motion = Mock(), Mock()
        def forward(q):
            pose = np.eye(4)
            pose[2, 3] = q[0]
            return np.stack([pose, pose])
        solver.forward.side_effect = forward
        solver.solve.side_effect = lambda goal, row, *_a, **_kw: (np.r_[goal[2,3],row[1:]], {})
        frame = (np.zeros(3), np.eye(3), 0., None)
        path = np.zeros((3, 38))
        path[:, 0] = [.1,.08,.09]
        with self.assertLogs() as log:
            rows = path.copy()
            chasen_live.ensure_clearance(motion, solver, rows, frame, .085, "F01")
            np.testing.assert_allclose(rows[:,0], [.1,.087,.09])
            motion.last_receipt = dict(command=path[0])
            cfg = dict(rejoin_frames=1, utensil_feedback=dict(joint_speed_rad_s=.05))
            poses = np.stack([forward(row)[0] for row in path])
            chasen_live.resume_ik(motion, solver, path, np.array([0.,.01,.02]), poses, cfg, 0, "ik",
                                  clearance=(frame,.085))
        self.assertIn("F01", log.output[0])
        self.assertIn("F02", log.output[1])
        _, sent, times = motion.segment.call_args.args
        np.testing.assert_array_equal(sent, rows)
        self.assertLessEqual(np.max(abs(np.diff(sent[:,0]))/np.diff(times)), .050001)
        solver.solve.side_effect = lambda goal, row, *_a, **_kw: (row, {})
        with self.assertRaises(GraspNotConverged):
            chasen_live.ensure_clearance(motion, solver, path, frame, .085, "F01")
        motion.segment.assert_called_once()
