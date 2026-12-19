import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


class GraspTrackingTest(unittest.TestCase):
    def setUp(self):
        try:
            from kata.trajectory import grasp_path
        except ModuleNotFoundError as exc:
            self.skipTest(f"Wrist-DP image required: {exc.name}")
        import numpy as np
        self.path = grasp_path
        self.config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        self.spec = self.config["grasps"]["right-cup"]["live_checkpoint"]
        self.target = np.array([.2760, -.2948, -.3783])
        self.measured = np.arange(38) / 100.
        self.measured[:3] = self.target + [.0068, .0101, .0076]
        command = self.measured.copy()
        command[:3] -= [.0047, .0156, .0018]
        self.now = 1_000_000_000
        self.motion = Mock()
        self.motion.last_receipt = dict(command=command.tolist(), sent_ns=0)
        self.motion.job.ask.side_effect = self.feedback
        self.motion.stop.wait.side_effect = self.advance
        self.motion.waypoint_receipt.side_effect = self.send
        self.gain = 1.
        self.freeze_stamp = False
        self.tick = self.now
        self.solver = Mock()
        def forward(q):
            pose = np.eye(4)
            pose[:3, 3] = q[:3]
            return np.stack([pose, pose])
        def solve(goal, reference, seed, hand):
            np.testing.assert_array_equal(reference[3:], command[3:])
            np.testing.assert_array_equal(goal[:3, :3], np.eye(3))
            return np.r_[goal[:3, 3], seed[3:]], {}
        self.solver.forward.side_effect = forward
        self.solver.solve.side_effect = solve

    def advance(self, seconds):
        self.now += round(seconds * 1e9)

    def feedback(self, route, *, history):
        self.assertEqual(route, "read-joints")
        self.assertTrue(history)
        if not self.freeze_stamp:
            self.tick = self.now
        q = self.measured.tolist()
        return dict(history=[(self.tick - dt, q) for dt in range(300_000_000, -1, -10_000_000)],
                    joints=q, stamp=self.tick)

    def send(self, segment):
        _, start, end, duration = self.motion.begin_waypoint.call_args.args
        self.measured += self.gain * (end - start)
        self.assertAlmostEqual(duration, 1.)
        self.advance(duration)
        return dict(command=end.tolist(), sent_ns=self.now)

    def track_sent_command(self, sent, goal):
        self.motion.last_receipt = dict(command=[*sent, *self.measured[3:]], sent_ns=self.now)
        with patch.object(self.path, "monotonic_ns", side_effect=lambda: self.now), \
                patch.object(self.path, "monotonic", side_effect=lambda: self.now * 1e-9):
            return self.path.settled_grasp_command(self.motion, self.solver, 0, 0, self.config, goal,
                                                   self.spec["tracking_tolerance_m"])

    def test_acknowledged_command_settles_with_the_recorded_tracking_offset(self):
        self.measured[:3] = [.2856983, -.2225642, -.3839738]
        sent = [.29516, -.23819, -.37667]
        goal = [.2963309, -.2391174, -.3769596]
        check = self.track_sent_command(sent, goal)
        self.assertTrue(check["converged"])
        self.assertEqual(check["convergence_method"], "settled_tracking")
        self.assertAlmostEqual(check["tracking_error_m"]*1000, 19.67, places=1)
        self.assertGreaterEqual(check["dwell_ns"], 200_000_000)
        self.assertGreater(check["observed_ns"] - check["sent_ns"], 200_000_000)

    def test_tracking_checks_the_ik_endpoint_and_requires_post_send_feedback(self):
        self.measured[:3] = 0.
        self.assertEqual(self.spec["tracking_tolerance_m"], .030)
        for command_x, frozen, accept in [
            (.030, False, True), (.03001, False, True), (.029, True, False)
        ]:
            with self.subTest(command_x=command_x, frozen=frozen):
                self.freeze_stamp = frozen
                sent = [command_x, 0., 0.]
                check = self.track_sent_command(sent, sent)
                self.assertEqual(check is not None, accept)
                if accept:
                    self.assertEqual(check["warning"], command_x > .030)

    def test_baseline_right_cup_hands_off_the_sent_command(self):
        self.check_final_handoff("right-cup")

    def test_v22_reports_noisy_predictions_and_uses_measured_stillness(self):
        import numpy as np
        result, log, spread = self.run_final_grasp(
            "right-cup", [.008, .015, .022, .028, .028], require_stability=True)
        self.assertEqual(result["predictions"], 3)
        np.testing.assert_allclose(spread, [0., .007, .014], atol=1e-8)
        self.assertEqual(log["prediction_samples"], 3)
        self.assertFalse(log["predictions_stable"])
        self.assertTrue(result["termination"]["prediction_spread_warning"])
        self.assertEqual(result["termination"]["convergence_method"], "settled_tracking")
        self.motion.begin_waypoint.assert_called_once()

    def test_v22_accepts_an_8mm_prediction_change_while_tracking_the_previous_endpoint(self):
        result, _, _ = self.run_final_grasp("right-cup", [.012, .012, .020], require_stability=True)
        self.assertEqual(result["predictions"], 3)
        self.assertAlmostEqual(result["termination"]["command_goal_error_m"], .008)
        self.motion.begin_waypoint.assert_called_once()

    def test_v22_waits_even_if_each_correction_is_small_and_the_palm_is_still(self):
        import numpy as np
        result, log, spread = self.run_final_grasp(
            "right-cup", [-.004, .004, -.004], require_stability=True)
        self.assertEqual(result["predictions"], 3)
        np.testing.assert_allclose(spread, [0., .008, .008], atol=1e-8)
        self.assertTrue(log["predictions_stable"])
        self.motion.begin_waypoint.assert_not_called()

    def test_v22_replaces_old_command_even_when_the_new_goal_matches_the_palm(self):
        import numpy as np
        result, _, _ = self.run_final_grasp("right-cup", [.016, 0., 0., 0.], require_stability=True)
        self.assertEqual(result["predictions"], 3)
        self.assertEqual(self.motion.begin_waypoint.call_count, 2)
        np.testing.assert_allclose(result["outputs"]["last_motion_receipt"]["command"][:3], self.measured[:3])

    def test_v22_still_palm_warns_without_chasing_residual(self):
        result, _, _ = self.run_final_grasp("right-cup", [.040]*3 + [.020]*3, require_stability=True)
        self.assertEqual(result["predictions"], 3)
        self.assertTrue(result["termination"]["warning"])
        self.assertAlmostEqual(result["termination"]["tracking_error_m"], .040)

    def test_prediction_spread_uses_a_common_robot_frame_as_the_wrist_moves(self):
        import numpy as np
        rule = dict(samples=3, max_spread_m=.010)
        goal = np.array([.15, -.2, .32])
        plans = []
        for yaw in (0., .25, .5):
            palm = np.eye(4)
            palm[:3, 3] = [yaw, .2, -.3]
            c, s = np.cos(yaw), np.sin(yaw)
            palm[:2, :2] = [[c, -s], [s, c]]
            delta = palm[:3, :3].T @ (goal - palm[:3, 3])
            plans.append(self.path.final_position_goal(palm, delta[None], np.eye(4))[None])
        self.assertTrue(self.path.prediction_window(plans, rule)["predictions_stable"])
        self.assertFalse(self.path.prediction_window(plans[:2], rule)["predictions_stable"])

    def test_v22_accepts_10mm_and_waits_above_it(self):
        import numpy as np
        from kata.tasks import TaskCatalog
        rule = TaskCatalog(Path("/kata/library")).tasks["sadocompletev2.2"]["right_cup_prediction_stability"]
        plans = [np.eye(4)[None] for _ in range(3)]
        for spread, accept in ((.010, True), (.01001, False)):
            with self.subTest(spread=spread):
                plans[-1][0, 0, 3] = spread
                self.assertEqual(self.path.prediction_window(plans, rule)["predictions_stable"], accept)

    def test_left_kettle_hands_off_at_the_dp_endpoint(self):
        self.check_final_handoff("kettle")

    def test_left_cup_hands_off_at_the_dp_endpoint(self):
        self.check_final_handoff("left-cup")

    def test_cloth_hands_off_when_the_dp_endpoint_is_42mm_from_teaching(self):
        self.check_final_handoff("chakin", dp_y_offset=.042)

    def test_kettle_retargets_during_interpolation_from_the_sent_joint_command(self):
        from tempfile import TemporaryDirectory
        from uuid import uuid4
        import numpy as np
        from kata import modules, taught
        from kata.skill_dialog import SkillJob

        cfg = taught.grasp_profile(self.config, "live")
        spec = self.path.grasp_window(cfg, "kettle")
        self.assertEqual((spec["replan_hz"],spec["command_duration_s"]), (2,1.))
        arm = self.path.ARM_INDICES[1][:3]
        goal = np.asarray(spec["grasp_xyz_m"])
        start = np.zeros(38)
        start[arm] = goal - [.1, 0., 0.]
        self.measured = start.copy()
        uid = str(uuid4())
        receipt = dict(frame=spec["start_frame"], command=start.tolist(), sent_ns=self.now-200_000_000)
        shot = dict(run_id=uid, target="kettle", side="left", source="fixed_depth", frame=cfg["ee_frame"],
                    camera="d435", landmark="body_center", session_id="depth", sequence=1,
                    monotonic_ns=receipt["sent_ns"]-200_000_000, xyz_m=spec["reference_object_xyz_m"])
        segments, observations, seeds = [], [], []

        def forward(q):
            poses = np.stack([np.eye(4), np.eye(4)])
            poses[1,:3,3] = q[arm]
            return poses
        def solve(pose, reference, seed, hand):
            seeds.append(seed.copy())
            command = reference.copy()
            command[arm] = pose[:3,3]
            return command, {}
        def begin(label, q0, q1, duration, **kwargs):
            segments.append((self.now, q0.copy(), q1.copy(), duration))
            return len(segments)-1
        def sent(key):
            begin_ns, q0, q1, duration = segments[key]
            elapsed = min((self.now-begin_ns)*1e-9, duration)
            command = q0 + (q1-q0)*(elapsed/duration)
            return dict(command=command.tolist(), elapsed=elapsed, sent_ns=self.now, done=elapsed>=duration)
        def finish(key, *, cut=False):
            if not cut:
                begin_ns, _, _, duration = segments[key]
                self.now = max(self.now, begin_ns + round(duration*1e9))
            result = sent(key)
            self.measured = np.asarray(result["command"])
            return result
        def observe(route, **args):
            self.assertEqual(route, "observe-grasp-wrist")
            observations.append(self.now)
            if segments:
                self.measured = np.array(sent(-1)["command"])
            return dict(observed_ns=self.now, stamps=[self.now-100_000_000,self.now], settling_joints=[],
                        target_visible=True, joints=[self.measured, self.measured])
        def predict(cfg, name, obs, palms):
            target = goal if len(observations)==1 else goal + [.012, 0., 0.]
            return (target - palms[-1,:3,3])[None]

        self.solver.forward.side_effect = forward
        self.solver.solve.side_effect = solve
        self.motion.begin_waypoint.side_effect = begin
        self.motion.poll_waypoint.side_effect = lambda key: sent(key) if sent(key)["done"] else None
        self.motion.waypoint_receipt.side_effect = finish
        job = SkillJob(dict(mode="live",run_id=uid,step=4,inputs={"last_motion_receipt":receipt,"fixed_kettle":shot}),observe)
        commands = np.tile(start, (spec["end_frame"]+1,1))
        with (TemporaryDirectory() as tmp, patch.object(modules,"RUNS",Path(tmp)), patch.object(modules,"MODE","live"),
              patch.object(self.path.taught_replay,"load",return_value=(None,commands,None,None)),
              patch.object(self.path.RemoteMotion,"for_skill",return_value=self.motion),
              patch.object(self.path,"TablePinocchioIK",return_value=self.solver),
              patch.object(self.path,"monotonic_ns",side_effect=lambda:self.now),
              patch.object(self.path,"monotonic",side_effect=lambda:self.now*1e-9)):
            modules.step_dir(job).mkdir(parents=True)
            result = self.path.grasp(job,cfg,"kettle",predict,self.motion.stop)
        np.testing.assert_array_equal(np.diff(observations), [500_000_000,500_000_000])
        self.assertEqual(segments[0][3],1.)
        np.testing.assert_allclose(segments[0][2][arm], goal)
        np.testing.assert_allclose(segments[1][1][arm], (start[arm] + goal) / 2)
        np.testing.assert_allclose(seeds[1],segments[1][1])
        self.assertAlmostEqual(segments[1][3],.62)
        self.assertTrue(all(np.max(np.abs((end-start)[arm]))/seconds <= .100001 for _,start,end,seconds in segments))
        self.assertEqual(result["termination"]["convergence_method"],"settled_tracking")
        np.testing.assert_allclose(np.array(result["outputs"]["last_motion_receipt"]["command"])[arm],goal+[.012,0.,0.])

    def run_final_grasp(self, name, offsets, *, dp_y_offset=0., require_stability=False):
        from tempfile import TemporaryDirectory
        from uuid import uuid4
        import numpy as np
        from kata import modules, taught
        from kata.skill_dialog import SkillJob
        from kata.tasks import TaskCatalog

        config = taught.grasp_profile(self.config, "live")
        if require_stability:
            task = TaskCatalog(Path("/kata/library")).tasks["sadocompletev2.2"]
            config["grasps"][name]["prediction_stability"] = task["right_cup_prediction_stability"]
        spec = self.path.grasp_window(config, name)
        object_anchor = name in {"kettle", "chakin"}
        delta = np.array([-.02,-.08,.015]) if spec["side"] == "left" else np.zeros(3)
        target = spec["grasp_xyz_m"] + delta + [0., dp_y_offset, 0.]
        self.measured[:3] = target
        self.measured[0] += .012
        self.gain = 0.  # A steady palm with a real tracking residual.
        uid = str(uuid4())
        receipt = dict(frame=spec["start_frame"], command=self.measured.tolist(), sent_ns=self.now-200_000_000)
        key = name if object_anchor else "bowl"
        origin = spec["reference_object_xyz_m" if object_anchor else "reference_bowl_xyz_m"]
        anchor = dict(run_id=uid, target=name, side=spec["side"], source="fixed_depth", xyz_m=(origin+delta).tolist(),
                      monotonic_ns=receipt["sent_ns"]-200_000_000, session_id="d435", sequence=2,
                      frame=config["ee_frame"], camera="d435", landmark=self.path.DEPTH_LANDMARKS.get(name, "bowl_center"))
        captures = []
        def observe(route, *, target, frame, after_ns):
            self.assertEqual((route, target), ("observe-grasp-wrist", name))
            self.now = max(self.now, after_ns + 1)
            captures.append(self.now)
            q = self.measured.copy()
            samples = [(stamp, q) for stamp in range(self.now-300_000_000, self.now, 10_000_000)
                       if stamp > after_ns]
            return dict(stamps=[self.now-100_000_000, self.now], observed_ns=self.now, target_visible=True,
                        joints=[q, q], settling_joints=samples)
        predict = Mock(side_effect=[np.array([[offset, 0., 0.]]) for offset in offsets])
        job = SkillJob(dict(mode="live", run_id=uid, step=4, inputs={"last_motion_receipt":receipt, "fixed_"+key:anchor}),
                       observe)
        commands = np.tile(self.measured, (spec["end_frame"]+1, 1))
        with (TemporaryDirectory() as tmp, patch.object(modules, "RUNS", Path(tmp)),
              patch.object(modules, "MODE", "live"),
              patch.object(self.path.taught_replay, "load", return_value=(None, commands, None, None)),
              patch.object(self.path.RemoteMotion, "for_skill", return_value=self.motion),
              patch.object(self.path, "TablePinocchioIK", return_value=self.solver),
              patch.object(self.path, "monotonic_ns", side_effect=lambda: self.now),
              patch.object(self.path, "monotonic", side_effect=lambda: self.now * 1e-9)):
            directory = modules.step_dir(job)
            directory.mkdir(parents=True)
            result = self.path.grasp(job, config, name, predict, self.motion.stop)
            log, spread = None, None
            if require_stability:
                log = json.loads((directory/"prediction-stability.json").read_text())
                preview = json.loads((directory/"operator-prediction.json").read_text())
                self.assertEqual(int(preview["timestamp_ns"]), log["observed_ns"])
                np.testing.assert_allclose(preview["points"][-1], log["goal_xyz_m"])
                with np.load(directory/"predictions.npz") as archive:
                    spread = archive["prediction_spread_m"]
                    self.assertEqual(archive["predictions_stable"][-1], log["predictions_stable"])
                    np.testing.assert_array_equal(archive["stamps_ns"][:, -1], captures)
                self.assertEqual(log["predictions"], result["predictions"])
                self.assertTrue(all(t1 > t0 for t0, t1 in zip(captures, captures[1:])))
        self.assertEqual(predict.call_args.args[2][key],anchor)
        self.assertNotIn("reference_goal_xyz_m", result["termination"])
        boundary = result["outputs"]["last_motion_receipt"]
        self.assertEqual(boundary["frame"], spec["end_frame"])
        self.assertEqual(boundary["command"], self.motion.last_receipt["command"])
        return result, log, spread

    def check_final_handoff(self, name, *, dp_y_offset=0.):
        import numpy as np
        result, _, _ = self.run_final_grasp(name, [-.016], dp_y_offset=dp_y_offset)
        self.assertEqual(result["predictions"], 1)
        self.assertAlmostEqual(result["termination"]["translation_m"], .016)
        self.motion.begin_waypoint.assert_called_once()
        side, endpoint = self.motion.begin_waypoint.call_args.kwargs["ik_target"]
        self.assertEqual(side, result["side"])
        np.testing.assert_allclose(endpoint, self.measured[:3] - [.016, 0., 0.])
        self.assertEqual(result["termination"]["convergence_method"], "settled_tracking")
        self.assertAlmostEqual(result["termination"]["tracking_error_m"], .016)
