from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
from policies.reference_replay.pinocchio_ik import IKError, IKFrames, IKPathError, TablePinocchioIK

from kata import modules, taught
from kata.motion_report import motion_steps, report_for
from kata.skill_dialog import SkillJob
from kata.tasks import TaskCatalog, TaskRunner
from kata.trajectory import preflight, taught_replay


LIBRARY = Path("/kata/library")


class MotionPreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = TaskCatalog(LIBRARY)
        cls.config = cls.catalog.profile_config("sadocompletev2.2", "sadocomplete")

    def test_phase_limits_for_both_arms_and_whisk_retry(self):
        config = self.catalog.profile_config("sadocompletev3.1", "sadocomplete")
        q = np.zeros(38)
        for check, limit in ((True, .002), (False, .005)):
            phase = taught_replay.ik_for_phase(config, preflight=check)
            for retry in ({}, config["chasen_dp3"]["approach_ik"]):
                settings = dict(phase["ik"], **retry, max_joint_correction_rad=0.)
                solver = TablePinocchioIK(np.eye(4), settings)
                for hand in (0, 1):
                    # Locked joints make the requested offset the exact residual.
                    goal = solver.forward(q)[hand].copy()
                    goal[0, 3] += limit - .00001
                    _, info = solver.solve(goal, q, q, hand)
                    self.assertAlmostEqual(info["position_error_m"], limit - .00001)
                    goal[0, 3] += .00002
                    for opts in ({}, dict(stalled_tolerance_m=.010, residual_tolerance_m=.010)):
                        with self.assertRaises(IKError) as err:
                            solver.solve(goal, q, q, hand, **opts)
                        self.assertEqual(err.exception.tolerances, (limit, settings["rotation_tolerance_rad"]))
                    goal = solver.forward(q)[hand].copy()
                    goal[0, 3] += .001
                    with self.assertRaises(IKError):
                        solver.solve(goal, q, q, hand, position_tolerance_m=.0005)
        self.assertNotIn("position_limit_m", config["ik"])

    def test_whisk_failure_is_located_and_independent_later_failures_survive(self):
        # D435 position of the whisk at the failed approach, in the shoulder frame.
        run_id = str(uuid4())
        shot = dict(xyz_m=[.4506042844057083, -.012616211548447609, -.3575481760501862],
                    camera="d435", source="fixed_depth", frame=self.config["ee_frame"], run_id=run_id,
                    target="chasen", side="right", landmark="whisk_upper_center",
                    session_id=1, sequence=1, monotonic_ns=1)
        steps = [dict(skill="reference-home-v1", args=dict(phase="start", first_frame=1600), action_ids=[]),
                 dict(skill="replay-taught-section", action_ids=[11], args=dict(first_frame=1600, last_frame=1840,
                      measured_grasp="chasen", observe_utensil="chasen", ik_grasp="chasen")),
                 dict(skill="reference-home-v1", args=dict(first_frame=9999), action_ids=[]),
                 dict(skill="reference-home-v1", args=dict(phase="return"), action_ids=[])]
        desc = motion_steps([dict(s, profile="sadocomplete") for s in steps], {11:dict(name="茶筅を掴む",
                            object="whisk")}, self.catalog.skills)
        calls = []
        def read_only(skill, **args):
            calls.append(skill)
            self.assertEqual(skill, "inspect-start-joints")
            return dict(joints=[0.] * 38)
        job = SkillJob(dict(mode="live", profile="sadocomplete", run_id=run_id, step=1,
                       args=dict(steps=desc, observations=dict(initial_tools=dict(chasen=shot)))), read_only)
        with patch("kata.motion_client.RemoteMotion.for_skill", side_effect=AssertionError("motion opened")):
            result = preflight.check(job, self.config, Event())
        self.assertEqual(calls, ["inspect-start-joints"])
        self.assertEqual(result["state"], "failed")
        home, whisk, invalid, end = result["rows"]
        self.assertFalse(home["issues"])
        self.assertEqual(whisk["action_ids"], [11])
        first = whisk["issues"][0]
        self.assertEqual((first["side"], first["first_frame"]), ("right", 1732))
        self.assertAlmostEqual(first["position_mm"], 2.26, places=2)
        self.assertLess(first["rotation_rad"], first["rotation_limit_rad"])
        self.assertEqual(first["last_frame"], 1767)
        self.assertTrue(invalid["issues"])
        self.assertEqual(end["label"], "終了時の初期姿勢")
        self.assertFalse(end["issues"])

    def test_placement_reports_right_bowl_and_accepts_a_fresh_center_bowl(self):
        job = preflight.RehearsalJob()
        job.selected_tools = {"bowl"}
        right = dict(target="bowl", side="right", xyz_m=[.315, -.260, -.397])
        job.anchors = {"bowl": right}
        job.moved = set()
        job.observed = {}
        job.observe = Mock(return_value=dict(observation=right))
        with self.assertRaisesRegex(preflight.ObservationUnavailable, "右側.*盆の手前中央"):
            job.startup_anchor("left-cup", {})
        job.observed.clear()
        center = dict(right, side="left", xyz_m=[.247, -.005, -.392])
        job.observe.return_value = dict(observation=center)
        self.assertEqual(job.startup_anchor("left-cup", {}), center)

    def test_model_feedback_advances_without_waiting_and_receipts_follow_samples(self):
        from kata.trajectory.kettle_return import fresh_feedback
        execution = dict(max_speed_rad_s=.3, command_hz=50, settle_seconds=.06, feedback_stale_seconds=.1)
        stop = Event()
        motion = preflight.ModelMotion(dict(execution=execution, ik={}), stop, np.zeros(38))
        motion.row = dict(pending=[], issues=[])
        with patch.object(stop, "wait", side_effect=AssertionError("real-time wait")):
            samples = list(fresh_feedback(motion, execution, after=motion.now_ns()))
        stamps = [stamp for _, stamp in samples]
        self.assertEqual(np.diff(stamps).tolist(), [20_000_000, 20_000_000])
        motion.segment("test", np.zeros((2, 38)), [0., .02])
        self.assertGreater(motion.last_receipt["sent_ns"], stamps[-1])
        stop.set()
        with self.assertRaises(InterruptedError):
            next(fresh_feedback(motion, execution))

    def test_all_bad_joints_speed_and_time_are_checked(self):
        row = dict(issues=[])
        q = np.zeros((5, 38))
        q[1:3, 0] = np.nan
        q[3, -1] = 3.2
        q[2, 4] = .2
        preflight.check_commands(row, q, np.arange(5) / 50., np.arange(7, 12), self.config, speed=1.)
        self.assertEqual({(r["joint"], r["first_frame"], r["last_frame"]) for r in row["issues"]},
                         {("right_shoulder_pitch", 8, 9), ("left_thumb_pip", 10, 10),
                          ("left_thumb_pip", 10, 11), ("right_forearm", 9, 10)})
        with self.assertRaisesRegex(ValueError, "時刻"):
            preflight.check_commands(row, q, np.zeros(5), np.arange(5), self.config)

    def test_standalone_approach_checks_first_prediction_without_motion(self):
        task = "approach-chasen-dp"
        steps = motion_steps(self.catalog.steps(task, "start"), {}, self.catalog.skills)
        q = [0.] * 38
        def predict(skill, **args):
            self.assertEqual((skill, args), ("check-pickup-target", dict(pickup="chasen")))
            return dict(start=q, command=q, duration=1., goal_xyz_m=[.3, 0., -.3])
        job = SkillJob(dict(mode="recorded", profile="sadocomplete", run_id=str(uuid4()), step=1,
                            args=dict(steps=steps, observations={})), predict)
        result = preflight.check(job, self.config, Event())
        self.assertEqual(result["state"], "checked", result["message"])
        self.assertEqual(result["rows"][0]["initial_goal_xyz_m"], [.3, 0., -.3])
        self.assertTrue(result["rows"][0]["pending"])

    def test_cancel_during_joint_read_propagates(self):
        job = SkillJob(dict(mode="live", args=dict(steps=[])), Mock(side_effect=InterruptedError("停止")))
        with self.assertRaises(InterruptedError):
            preflight.check(job, self.config, Event())

    def test_startup_observation_never_reads_an_unselected_tool_or_its_cached_pose(self):
        model = preflight.RehearsalJob()
        model.selected_tools = {"caddy"}
        model.anchors = {"kensui": {"side": "left"}}
        model.moved = set()
        model.observed = {}
        model.observe = Mock(return_value=dict(observation=None, reason="蓋の深度を確認できません"))
        for name in ("kensui", "chasen"):
            with self.assertRaises(preflight.AtRuntime):
                model.startup_anchor(name, {})
        model.observe.assert_not_called()
        with self.assertRaisesRegex(preflight.ObservationUnavailable, "棗.*蓋の深度を確認できません"):
            model.startup_anchor("caddy", {})
        self.assertEqual(model.observe.call_args.kwargs["target"], "caddy")

    def test_projected_kensui_keeps_the_source_image_timestamp_during_rehearsal(self):
        run_id = str(uuid4())
        frame = dict(sequence=5, session_id=1, monotonic_ns=100, timestamp_ns=200)
        region = dict(frame, target="kensui", run_id=run_id)
        shot = dict(frame, target="kensui", run_id=run_id, selection="initial", source="fixed_rgb_plane",
                    height_source="teaching", side="left", camera="d435", frame=self.config["ee_frame"],
                    landmark="rim_center", xyz_m=[.35, .39, -.37], quality=dict(plane_z_m=-.37,
                    rim_method="projected_bowl_outline", startup_region=region))
        model = preflight.RehearsalJob(run_id=run_id, inputs=dict(initial_tools={"kensui": shot}))
        model.selected_tools = {"kensui"}
        model.anchors = {"kensui": shot}
        model.row = dict(pending=[])
        result = taught.observe_tool(model, self.config, "kensui", after_ns=110)
        self.assertEqual(result, shot)
        np.testing.assert_equal(taught.grasp_depth_xyz(self.config, "kensui", {"side": "left"}, result, run_id), shot["xyz_m"])
        live = SkillJob(dict(model, uses_startup_scene=True), lambda *args, **kwargs: shot)
        with self.assertRaisesRegex(preflight.ObservationUnavailable, "新しいD435深度"):
            taught.observe_tool(live, self.config, "kensui", after_ns=110)
        with self.assertRaises(preflight.ObservationUnavailable):
            taught.grasp_depth_xyz(self.config, "kensui", {"side": "left"}, dict(result, monotonic_ns=110), run_id)

    def test_ik_failures_across_subpaths_and_candidate_retries(self):
        failures = []
        solver = Mock(settings={"report_ik_failures": failures.extend})
        solver.solve.side_effect = IKError("right IK", side="right")
        reference = np.zeros(38)
        for frame in (12, 51):
            path = IKFrames(solver)
            self.assertIs(path.solve(frame, np.eye(4), reference, reference, 0), reference)
            path.finish()
        self.assertEqual([f for f, _ in failures], [12, 51])
        candidate = IKFrames(solver)
        candidate.solve(57, np.eye(4), reference, reference, 0)
        with self.assertRaises(IKPathError):
            candidate.finish(require_solution=True)
        self.assertEqual(len(failures), 2)
        solver.settings = {}
        with self.assertRaises(IKPathError):
            IKFrames(solver).solve(12, np.eye(4), reference, reference, 0)

    def test_selected_home_skips_preflight(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        inspect = Mock()
        seen = []

        def run_step(skill, profile, mode, output, stop, progress):
            seen.append((skill["id"], skill["args"]))
            return dict(outputs={})

        runner = TaskRunner(LIBRARY, root, "live", run_step, preflight=inspect)
        self.addCleanup(runner.close)
        task = "sadocompletev3.1"
        selected = runner.catalog.action_options[task][1]
        run_id = str(uuid4())
        runner.start(task, "home", run_id, action_ids=[selected["id"]])
        worker = runner.worker
        if worker:
            worker.join(5)
        state = modules.read(root/run_id/"state.json")
        self.assertEqual(state["state"], "complete", state["message"])
        inspect.assert_not_called()
        self.assertNotIn("preflight", state)
        self.assertEqual(seen, [("reference-home-v1", {"first_frame": selected["reference"]["start_frame"]})])

    def test_executor_stops_before_first_movement_and_keeps_full_report(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        seen = []
        def run_step(skill, profile, mode, output, stop, progress):
            seen.append(skill["id"])
            return dict(outputs=dict(initial={"id":"camera"}))
        def inspect(directory, mode, step, checks, inputs):
            self.assertEqual(inputs["initial"], {"id":"camera"})
            self.assertEqual(checks[-1]["args"], dict(phase="return"))
            return report_for([dict(step=s["step"], label=s["label"], pending=[],
                issues=[dict(text="未収束")] if s["operation"] == "approach" else []) for s in checks])
        runner = TaskRunner(LIBRARY, root, "recorded", run_step, preflight=inspect)
        self.addCleanup(runner.close)
        run_id = str(uuid4())
        runner.start("sadocupyakan-v2", "start", run_id)
        worker = runner.worker
        if worker:
            worker.join(5)
        state = modules.read(root/run_id/"state.json")
        self.assertEqual(state["state"], "error", state["message"])
        self.assertEqual(state["error"]["code"], "motion_preflight_failed")
        self.assertEqual(state["skill"], "check-motion-plan")
        self.assertEqual(seen, ["observe-anchor"])
        self.assertEqual(state["preflight"], modules.read(root/run_id/"motion-preflight.json"))
        self.assertEqual(state["message"].count("未収束"), 2)
        self.assertEqual(runner.start("sadocupyakan-v2", "start", run_id), state)
        self.assertEqual(seen, ["observe-anchor"])
