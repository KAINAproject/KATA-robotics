import json
from pathlib import Path
import unittest

from kata.grasp_geometry import GraspConvergence, check_reference_grasp, first_entry, grasp_windows, next_grasp_waypoint


class GraspGeometryTest(unittest.TestCase):
    def setUp(self):
        self.rules = dict(prediction_translation_m=.005, settled_radius_m=.005,
                          settled_spread_m=.005, settled_seconds=.2)
        self.gate = GraspConvergence(self.rules, (0,0,0), 10)

    def sample(self, t_ms, x=0., step=.005):
        return self.gate.update(t_ms*1_000_000, (x,0.,0.), (step,0.,0.,.3,0.,0.))

    def test_first_entry_includes_the_boundary(self):
        self.assertEqual(first_entry([(.11,0,0),(.1,0,0),(.02,0,0)], (0,0,0), .1), 1)
        with self.assertRaises(ValueError):
            first_entry([(.101,0,0)], (0,0,0), .1)

    def test_final_grasp_xyz_uses_the_observed_palm_axes_and_the_demonstrated_orientation(self):
        try:
            from kata.trajectory.grasp_path import final_position_goal
        except ModuleNotFoundError as exc:
            self.skipTest(f"Wrist-DP image required: {exc.name}")
        import numpy as np
        palm = np.eye(4)
        palm[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        palm[:3, 3] = [.3, -.2, -.4]
        taught = np.eye(4)
        goal = final_position_goal(palm, np.array([[.02, .01, 0.]]), taught)
        np.testing.assert_allclose(goal[:3, 3], [.29, -.18, -.4])
        np.testing.assert_array_equal(goal[:3, :3], taught[:3, :3])
        palm[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        goal = final_position_goal(palm, np.array([[.02, .01, 0.]]), taught)
        np.testing.assert_allclose(goal[:3, 3], [.3, -.19, -.42])
        np.testing.assert_array_equal(goal[:3, :3], taught[:3, :3])
        with self.assertRaises(ValueError):
            final_position_goal(palm, np.zeros((20, 6)), taught)

    def test_recorded_grasp_reference_warns_beyond_one_centimeter(self):
        cfg = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        spec = cfg["grasps"]["chasen"]
        self.assertEqual(spec["goal_tolerance_m"], .005)
        tol = spec["reference_grasp_tolerance_m"]
        self.assertEqual(tol, .010)
        for distance in (.005119940991120628, .010, .010001):
            check = check_reference_grasp({"converged":True}, [distance,0,0], [0,0,0], tol)
            self.assertTrue(check["converged"])
            self.assertEqual(check.get("position_warning", False), distance > tol)
        self.assertFalse(check_reference_grasp({"converged":False}, [0,0,0], [0,0,0], tol)["converged"])

    def test_crossing_target_while_moving_does_not_finish(self):
        for t, x in [(0, -.004), (100, 0.), (200, .004), (300, .010), (400, .015)]:
            self.assertFalse(self.sample(t, x=x)["converged"])
        last = self.sample(500, x=.015, step=.020)
        self.assertTrue(last["converged"])
        self.assertEqual((last["samples"], last["dwell_ns"]), (3, 200_000_000))

    def test_crossing_warning_threshold_does_not_restart_dwell(self):
        for ms, x in [(0, .0049), (100, .0049), (190, .0051), (200, .0051)]:
            result = self.sample(ms, x=x)
            self.assertEqual(result["converged"], ms == 200)
        self.assertEqual(result["dwell_ns"], 200_000_000)

    def test_rotation_in_place_prevents_handoff_and_gaps_restart_dwell(self):
        from math import sin, cos, radians
        for ms, degrees in [(0, 0), (100, 1), (200, 2), (500, 2), (600, 2), (700, 2)]:
            c, s = cos(radians(degrees)), sin(radians(degrees))
            rotation = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            check = self.gate.update(ms*1_000_000, (0.,0.,0.), rotation=rotation)
            self.assertEqual(check["converged"], ms == 700)

    def test_prediction_uses_current_step_and_settling_uses_all_measured_samples(self):
        self.sample(0, x=.02)
        self.gate.observe(70_000_000,(0.,0.,0.))
        self.assertFalse(self.sample(100,step=.012)["converged"])
        self.gate.observe(160_000_000,(.001,0.,0.))
        self.assertFalse(self.sample(200,step=.006)["converged"])
        self.assertTrue(self.sample(275,step=.005)["converged"])

    def test_short_prediction_converges_at_the_stable_measured_position(self):
        gate = GraspConvergence(self.rules, None, 5)
        step = (.000142, 0., 0., .08, 0., 0.)
        self.assertFalse(gate.update(0, (.31, -.24, -.35), step)["converged"])
        self.assertFalse(gate.update(300_000_000, (.31, -.2401, -.35), step)["converged"])
        check = gate.update(600_000_000, (.31, -.24, -.3502), step)
        self.assertTrue(check["converged"])
        self.assertIsNone(check["distance_m"])

    def test_prediction_extent_cannot_block_a_stationary_palm(self):
        gate = GraspConvergence(self.rules, None, 5)
        for ms in (0, 150, 300):
            check = gate.update(ms*1_000_000, (.262, -.266, -.324), (.00108, 0., 0.), path_extent_m=.01271)
            self.assertEqual(check["converged"], ms == 300)

    def test_grasp_waypoint_advances_from_the_last_command(self):
        points = [(x, 0., 0.) for x in (.00078, .00231, .00404, .00553)]
        self.assertEqual(next_grasp_waypoint(points, (.002, 0., 0.), .002), 2)
        self.assertIsNone(next_grasp_waypoint(points, (.0055, 0., 0.), .002))

    def test_cup_hub_controller_executes_first_point_even_below_ik_tolerance(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        try:
            from kata.trajectory import wrist_dp
        except ModuleNotFoundError as exc:
            self.skipTest(f"Wrist-DP image required: {exc.name}")
        import numpy as np

        confirmed = self.enterContext(patch.object(wrist_dp, "settled_grasp_command", return_value={"stationary": True}))
        config = json.loads(Path("/kata/library/profiles/sadocupyakan-v2.json").read_bytes())
        config["cup_pick"]["waypoint_selection"] = "first"  # A saved first-point-only run.
        config["cup_pick"]["replan_hz"] = 10
        joints = np.zeros(38)
        poses = np.stack([np.eye(4), np.eye(4)])
        solver = Mock()
        solver.forward.return_value = poses
        solver.solve.return_value = joints, None
        path = np.zeros((10, 6))
        path[0, 0], path[1:, 0] = .001, .020
        policy, motion, job = Mock(), Mock(), Mock()
        policy.predict_grasp.side_effect = (path, np.zeros_like(path))
        job.ask.side_effect = [dict(observed_ns=t, stamps=[t-100_000_000, t], joints=[joints, joints],
                                    target_visible=True) for t in (100_000_000, 200_000_000)]
        motion.last_command, motion.last_receipt = joints.copy(), {"sent_ns": 0}
        motion.waypoint_receipt.return_value = {"command": joints.tolist(), "sent_ns": 200_000_000}
        data = dict(commands=np.stack([joints, joints]), nominal=np.stack([poses, poses]),
                    taught_joints=np.stack([joints, joints]))
        pick = wrist_dp.Phase("right", "pick", 0, 1, 2, 3)
        with TemporaryDirectory() as temp, patch.object(wrist_dp, "step_dir", return_value=Path(temp)), \
                patch.object(wrist_dp, "TablePinocchioIK", return_value=solver), \
                patch.object(wrist_dp, "monotonic_ns", return_value=200_000_000), patch.object(wrist_dp, "preview"):
            wrist_dp.correct_live_grasp(job, config, policy, pick, data, 1, motion)
            log = [json.loads(s) for s in (Path(temp)/"wrist_refinement.jsonl").read_text().splitlines()]
        confirmed.assert_called_once()
        self.assertEqual([row["selected_waypoint"] for row in log], [1, None])
        self.assertEqual([row["prediction_converged"] for row in log], [False, True])
        np.testing.assert_array_equal(solver.solve.call_args.args[0][:3, 3], path[0, :3])
        motion.begin_waypoint.assert_called_once()
        self.assertEqual(motion.begin_waypoint.call_args.args[-1], .1)
        self.assertTrue(motion.waypoint_receipt.call_args.kwargs["cut"])

    def test_cups_execute_one_update_toward_the_first_unreached_pose(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        try:
            from kata.trajectory import wrist_dp
        except ModuleNotFoundError as exc:
            self.skipTest(f"Wrist-DP image required: {exc.name}")
        import numpy as np

        self.enterContext(patch.object(wrist_dp, "settled_grasp_command", return_value={"stationary": True}))
        config = json.loads(Path("/kata/library/profiles/sadocupyakan-v2.json").read_bytes())
        self.assertEqual(config["cup_pick"]["waypoint_selection"], "first_unreached")
        config["cup_pick"]["replan_hz"] = 10
        teaching = json.loads(Path("/reference/reference.json").read_bytes())["commands_rad"]
        solver = wrist_dp.TablePinocchioIK(np.eye(4), config["ik"])
        # First waypoint is already within 2 mm. The second is 200 ms into the forecast.
        path = np.zeros((10, 6))
        path[:, 0] = [.001, .006, .008, .009, .010, .012, .014, .016, .018, .020]
        for hand, (side, frame) in enumerate((("right", 48), ("left", 373))):
            with self.subTest(side=side), TemporaryDirectory() as temp:
                q = np.array(teaching[frame])
                poses = solver.forward(q)
                policy, motion, job = Mock(), Mock(), Mock()
                policy.predict_grasp.side_effect = (path, np.zeros_like(path))
                motion.last_command, motion.last_receipt = q.copy(), {"sent_ns": 0}
                motion.apply_fingers.side_effect = lambda cmd: cmd
                motion.waypoint_receipt.return_value = {"command": q.tolist(), "sent_ns": 200_000_000}
                job.ask.side_effect = [dict(observed_ns=t, stamps=[t-100_000_000, t], joints=[q, q],
                                            target_visible=True) for t in (100_000_000, 200_000_000)]
                data = dict(commands=np.stack([q, q]), nominal=np.stack([poses, poses]), taught_joints=np.stack([q, q]))
                with patch.object(wrist_dp, "step_dir", return_value=Path(temp)), patch.object(wrist_dp, "preview"), \
                        patch.object(wrist_dp, "monotonic_ns", return_value=200_000_000):
                    wrist_dp.correct_live_grasp(job, config, policy, wrist_dp.Phase(side, "pick", 0, 1, 2, 3),
                                                data, 1, motion)
                rows = [json.loads(s) for s in (Path(temp)/"wrist_refinement.jsonl").read_text().splitlines()]
                self.assertEqual([r["selected_waypoint"] for r in rows], [2, None])
                self.assertEqual([r["prediction_converged"] for r in rows], [False, True])
                _, start, command, duration = motion.begin_waypoint.call_args.args
                self.assertEqual(duration, .1)
                endpoint, _ = wrist_dp.grasp_waypoint(solver, q, q, hand, poses[hand], path[1:2],
                                                       cup=None, entry_offset=None, tick=0)
                np.testing.assert_allclose(command, start + .5 * (endpoint - start), atol=1e-10)
                self.assertGreater(np.linalg.norm(solver.forward(command)[hand,:3,3] - poses[hand,:3,3]), .001)

    def test_one_hz_replays_curved_forecast_and_rejoins_at_receipt(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        try:
            from kata.trajectory import wrist_dp
        except ModuleNotFoundError as exc:
            self.skipTest(f"Wrist-DP image required: {exc.name}")
        import numpy as np

        self.enterContext(patch.object(wrist_dp, "settled_grasp_command", return_value={"stationary": True}))
        config = json.loads(Path("/kata/library/profiles/sadocupyakan-v2.json").read_bytes())
        self.assertEqual(config["cup_pick"]["replan_hz"], 1)
        teaching = json.loads(Path("/reference/reference.json").read_bytes())["commands_rad"]
        solver = wrist_dp.TablePinocchioIK(np.eye(4), config["ik"])
        path = np.zeros((10, 6))
        path[:5, 0] = [.001, .005, .008, .011, .014]
        path[5:, 0] = .014
        path[5:, 1] = np.arange(1, 6) * .003
        for hand, (side, frame) in enumerate((("right", 48), ("left", 373))):
            with self.subTest(side=side), TemporaryDirectory() as temp:
                q = np.array(teaching[frame])
                poses = solver.forward(q)
                reference = np.stack((q, q))
                reference[1, wrist_dp.FINGER_JOINTS] += .1
                data = dict(commands=reference, nominal=np.stack((poses, poses)), taught_joints=reference)
                pick = wrist_dp.Phase(side, "pick", 0, 1, 2, 3)
                clock, starts, segments = [1.], [], []
                def wait(seconds):
                    clock[0] += seconds
                def now_ns():
                    return round(clock[0] * 1e9)
                def request(route, **args):
                    if route == "observe-grasp-wrist":
                        starts.append(clock[0])
                        wait(.09)
                        return dict(observed_ns=now_ns(), stamps=[now_ns()-100_000_000, now_ns()],
                                    joints=[q, q], target_visible=True)
                    if route == "begin-motion":
                        segments.append(args)
                        return {"done":False}
                    self.assertEqual(route, "cut-motion")
                    return {"done":True, "command":segments[-1]["commands"][-2], "sent_ns":now_ns()}
                job, policy = Mock(), Mock()
                job.ask.side_effect = request
                policy.predict_grasp.side_effect = (path, np.zeros_like(path))
                stop = Mock(failure=None)
                stop.is_set.return_value = False
                stop.wait.side_effect = wait
                motion = wrist_dp.RemoteMotion(job, stop)
                motion.last_command, motion.last_receipt = q.copy(), {"sent_ns": 0}
                with patch.object(wrist_dp, "step_dir", return_value=Path(temp)), patch.object(wrist_dp, "preview"), \
                        patch.object(wrist_dp, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(wrist_dp, "monotonic_ns", side_effect=now_ns):
                    tail = wrist_dp.correct_live_grasp(job, config, policy, pick, data, 1, motion)
                self.assertEqual(starts, [1., 2.])
                self.assertEqual(len(segments), 1)
                ts, rows = segments[0]["times"], np.array(segments[0]["commands"])
                np.testing.assert_allclose(ts, [0., *np.arange(2, 11)/10])
                np.testing.assert_array_equal(rows[:, wrist_dp.FINGER_JOINTS], np.tile(q[wrist_dp.FINGER_JOINTS], (len(rows), 1)))
                goals = wrist_dp.root_path(poses[hand], path)
                for t, row in zip(ts[1:], rows[1:]):
                    error = goals[round(t*10)-1, :3, 3] - solver.forward(row)[hand, :3, 3]
                    self.assertLessEqual(np.linalg.norm(error), config["ik"]["position_tolerance_m"])
                np.testing.assert_array_equal(tail[0], rows[-2])

    def test_unreached_waypoint_respects_rotation_and_pending_motion(self):
        try:
            from kata.trajectory.grasp_path import first_unreached_waypoint, root_path
        except ModuleNotFoundError as exc:
            self.skipTest(f"Wrist-DP image required: {exc.name}")
        import numpy as np

        palm = np.eye(4)
        path = np.zeros((4, 6))
        path[:, 0] = [.001, .004, .007, .010]
        path[0, 5] = .05
        goals = root_path(palm, path)
        ik = dict(position_tolerance_m=.002, rotation_tolerance_rad=.035)
        self.assertEqual(first_unreached_waypoint(goals, palm, palm, ik), 0)
        self.assertEqual(first_unreached_waypoint(goals, palm, goals[2], ik), 3)
        self.assertIsNone(first_unreached_waypoint(goals, palm, goals[-1], ik))

    def test_expired_bowl_observations_are_replaced_before_motion(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        try:
            from kata.trajectory import wrist_dp
        except ModuleNotFoundError as exc:
            self.skipTest(f"Wrist-DP image required: {exc.name}")
        import numpy as np

        self.enterContext(patch.object(wrist_dp, "settled_grasp_command", return_value={"stationary": True}))
        config = wrist_dp.taught.grasp_profile(
            json.loads(Path("/kata/library/profiles/sadocupyakan-v2.json").read_bytes()), "live")
        q = np.asarray(json.loads(Path("/reference/reference.json").read_bytes())["commands_rad"][48])
        poses = wrist_dp.TablePinocchioIK(np.eye(4), config["ik"]).forward(q)
        data = dict(commands=np.stack([q, q]), nominal=np.stack([poses, poses]), taught_joints=np.stack([q, q]))
        for stages in (("observation", "prediction", "fresh"), ("prediction",) * 3):
            with self.subTest(stages=stages), TemporaryDirectory() as temp:
                from kata.skill_dialog import SkillJob
                anchor = dict(source=config["grasps"]["right-cup"]["bowl_position_source"],
                              monotonic_ns=1, run_id="test", side="right", xyz_m=[.4, -.24, -.4])
                job = SkillJob(dict(inputs={"initial":{"fixed_bowl":anchor}}, run_id="test"), Mock())
                motion, policy = Mock(), Mock()
                now = 1_000_000_000
                stamps = []

                def observe(route, *, target, after_ns):
                    nonlocal now
                    self.assertEqual((route, target), ("observe-grasp-wrist", "right-cup"))
                    self.assertEqual(after_ns, stamps[-1] if stamps else anchor["monotonic_ns"]+125_000_000)
                    now += 100_000_000
                    stamp = now
                    stamps.append(stamp)
                    if stages[len(stamps)-1] == "observation":
                        now += 901_000_000
                    return dict(observed_ns=stamp, stamps=[stamp-100_000_000, stamp],
                                target_visible=True, joints=[q, q])

                def predict(*args):
                    nonlocal now
                    self.assertEqual(args[2]["bowl"], anchor)
                    path = np.zeros((1, 3))
                    if stages[len(stamps)-1] == "prediction":
                        path[:, 0] = .012
                        now += 901_000_000
                    return path

                job.ask.side_effect = observe
                policy.predict_grasp.side_effect = predict
                motion.last_command, motion.last_receipt = q.copy(), {"sent_ns": 0}
                with patch.object(wrist_dp, "step_dir", return_value=Path(temp)), patch.object(wrist_dp, "preview"), \
                        patch.object(wrist_dp, "monotonic_ns", side_effect=lambda: now):
                    args = (job, config, policy, wrist_dp.Phase("right", "pick", 0, 1, 2, 3), data, 1, motion)
                    if stages[-1] == "fresh":
                        wrist_dp.correct_live_grasp(*args)
                    else:
                        with self.assertRaisesRegex(wrist_dp.ObservationUnavailable, "901 ms.*900 ms、3回"):
                            wrist_dp.correct_live_grasp(*args)
                rows = [json.loads(s) for s in (Path(temp)/"wrist_refinement.jsonl").read_text().splitlines()]
                self.assertEqual([r["observation_attempt"] for r in rows], [1, 2, 3])
                self.assertEqual([r["image_monotonic_ns"] for r in rows], stamps)
                self.assertEqual(policy.predict_grasp.call_count, len(stages)-stages.count("observation"))
                motion.begin_segment.assert_not_called()
                motion.begin_waypoint.assert_not_called()
                motion.segment.assert_not_called()

    def test_live_cup_correction_interpolates_the_single_xyz_with_the_taught_orientation(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        try:
            from kata.trajectory import wrist_dp
        except ModuleNotFoundError as exc:
            self.skipTest(f"Wrist-DP image required: {exc.name}")
        import numpy as np
        from scipy.spatial.transform import Rotation
        from kata.skill_dialog import SkillJob

        raw = json.loads(Path("/kata/library/profiles/sadocupyakan-v2.json").read_bytes())
        self.enterContext(patch.object(wrist_dp, "settled_grasp_command", return_value={"stationary": True}))
        config = wrist_dp.taught.grasp_profile(raw, "live")
        teaching = np.asarray(json.loads(Path("/reference/reference.json").read_bytes())["commands_rad"])
        solver = wrist_dp.TablePinocchioIK(np.eye(4), config["ik"])
        for hand, (side, frame, region) in enumerate((("right", 48, "initial"), ("left", 373, "handover"))):
            with self.subTest(side=side), TemporaryDirectory() as tmp:
                q = teaching[frame]
                grasp_q = q.copy()
                grasp_q[wrist_dp.ARM_INDICES[hand][-1]] += .07
                poses = solver.forward(q)
                taught_pose = solver.forward(grasp_q)[hand]
                point = np.array([[.013, 0., 0.]])
                goal = wrist_dp.final_position_goal(poses[hand], point, taught_pose)
                anchor = dict(source="fixed_depth", monotonic_ns=1, run_id="test", side=side)
                job = SkillJob(dict(inputs={region: {"fixed_bowl": anchor}}, run_id="test"), Mock())
                motion, policy = Mock(), Mock()
                motion.last_command, motion.last_receipt = q.copy(), {"sent_ns": 0}
                motion.apply_fingers.side_effect = lambda cmd: cmd
                motion.waypoint_receipt.side_effect = lambda *a, **kw: {
                    "command": motion.begin_waypoint.call_args.args[2].tolist(), "sent_ns": 1_500_000_000}
                job.ask = Mock(side_effect=[
                    dict(observed_ns=t, stamps=[t-100_000_000, t], joints=[q, q], target_visible=True)
                    for t in (500_000_000, 1_500_000_000)])
                policy.predict_grasp.side_effect = (point, np.zeros_like(point))
                data = dict(commands=np.stack([q, grasp_q]), nominal=np.stack([poses, solver.forward(grasp_q)]),
                            taught_joints=np.stack([q, grasp_q]))
                with patch.object(wrist_dp, "step_dir", return_value=Path(tmp)), patch.object(wrist_dp, "preview"), \
                        patch.object(wrist_dp, "monotonic_ns", side_effect=lambda: job.ask.call_count*1_000_000_000-500_000_000):
                    wrist_dp.correct_live_grasp(job, config, policy, wrist_dp.Phase(side, "pick", 0, 1, 2, 3), data, 1, motion)
                motion.begin_waypoint.assert_called_once()
                _, start, command, duration = motion.begin_waypoint.call_args.args
                np.testing.assert_array_equal(start, q)
                self.assertEqual(duration, 1.)
                actual = solver.forward(command)[hand]
                self.assertLessEqual(np.linalg.norm(actual[:3, 3]-goal[:3, 3]), config["ik"]["position_tolerance_m"])
                angle = Rotation.from_matrix(taught_pose[:3, :3].T @ actual[:3, :3]).magnitude()
                self.assertLessEqual(angle, config["ik"]["rotation_tolerance_rad"])
                motion.begin_segment.assert_not_called()

    def test_diameter_reacquisition_and_fresh_observations(self):
        self.sample(0, x=-.004)
        self.sample(100, x=0.)
        self.assertEqual(self.sample(200, x=.004)["samples"],2)
        self.assertEqual(self.sample(401)["samples"],1)
        with self.assertRaisesRegex(ValueError, "advance"):
            self.sample(401)
        self.assertFalse(self.sample(440)["converged"])
        self.assertFalse(self.sample(480)["converged"])
        self.assertTrue(self.sample(601)["converged"])

    def test_teaching_approaches_reach_the_measured_grasp(self):
        root = Path(__file__).resolve().parents[1]
        library = Path("/kata/library") if Path("/kata/library").is_dir() else root/"library"
        bundle = Path("/sadocomplete") if Path("/sadocomplete").is_dir() else root/"assets/sadocomplete"
        config = json.loads((library/"profiles/sadocomplete.json").read_bytes())
        windows = grasp_windows(config, bundle)
        self.assertEqual({k:(s["start_frame"],s["grasp_frame"]) for k,s in windows.items()},
                         {"right-cup":(77,110),"kettle":(425,520),"left-cup":(889,950),"chakin":(1369,1420),"chasen":(1703,1780)})
        for spec in windows.values():
            self.assertLess(spec["start_frame"],spec["preclosure_frame"])
            self.assertEqual(spec["end_frame"],spec["grasp_frame"])
            self.assertLess(spec["end_frame"],spec["recorded_until_frame"])
        self.assertEqual(windows["kettle"]["entry_radius_m"], .10)
        del config["grasps"]["kettle"]["entry_radius_m"]
        self.assertEqual(grasp_windows(config, bundle)["kettle"]["start_frame"], 498)

    def test_unconverged_error_survives_the_service_boundary_and_retried_step(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from kata import modules
        from kata.detection import GraspNotConverged
        from kata.http_client import raise_detail

        detail = modules.error_detail(GraspNotConverged("教示の終了までに未収束"))
        with self.assertRaises(GraspNotConverged):
            raise_detail(detail)
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            job = {"step":1,"operation":"grasp"}
            service = Mock()
            service.name = "trajectory/wrist-dp"
            modules.write(directory/"request.json",dict(job,service=service.name))
            modules.write(directory/"failure.json",detail)
            with patch.object(modules,"step_dir",return_value=directory), self.assertRaises(GraspNotConverged):
                modules.skill_once(service,dict(job, skill_call_id="retry"))
            service.handle.assert_not_called()

    def test_grasp_skill_uses_full_live_path_and_hands_off_last_receipt(self):
        from importlib.util import find_spec
        if find_spec("policies") is None:
            self.skipTest("Wrist-DP image required")
        try:
            from kata.trajectory import artifacts, grasp_path
        except ModuleNotFoundError as exc:
            self.skipTest(f"Wrist-DP image required: {exc.name}")
        from contextlib import ExitStack
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        import numpy as np
        spec = dict(side="right",policy="grasp_path",start_frame=5,end_frame=8,preclosure_frame=6,
                    grasp_frame=8,recorded_until_frame=10,grasp_xyz_m=[0,0,0],checkpoint_sha256="model")
        config = dict(grasps={"test":spec},grasp_control=self.rules,reference={"fps":10},ik={"position_tolerance_m":.002},
                      cameras={"max_age_ms":500}, execution=dict(settle_seconds=1, command_hz=50, feedback_stale_seconds=.3))
        teaching = np.repeat(np.arange(15)[:,None]*.01,38,axis=1)
        prediction = np.zeros((10,6))
        prediction[0,0] = .001
        def forward(q):
            poses = np.stack([np.eye(4),np.eye(4)])
            poses[0,0,3] = q[0]
            return poses
        for mode, near, long_path in (("recorded",False,False),("recorded",True,False),
                                      ("live",False,False),("live",False,True)):
            with self.subTest(mode=mode,near=near,long_path=long_path), TemporaryDirectory() as temp, ExitStack() as stack:
                directory = Path(temp)
                motion = Mock()
                sent = []
                clock = Mock()
                def begin(label,start,goal,period,*,ik_target,tracking_tolerance_m=None):
                    self.assertEqual(ik_target[0], "right")
                    self.assertEqual(ik_target[1].shape, (3,))
                    sent.append(goal.copy())
                    return len(sent)-1
                def read_feedback(route, *, history):
                    self.assertEqual(route, "read-joints")
                    stamp = clock.return_value = clock.return_value + 240_000_000
                    q = [.02] * 38
                    return dict(stamp=stamp, joints=q, history=[(stamp-i*20_000_000, q) for i in range(10,0,-1)])
                motion.job.ask.side_effect = read_feedback
                motion.begin_waypoint.side_effect = begin
                motion.waypoint_receipt.side_effect = lambda i,**kw: dict(command=(sent[i]*.9).tolist(), sent_ns=i+1)
                def ask(op, target, frame, after_ns):
                    joints = np.zeros(38)
                    joints[0] = 0. if near and frame >= 8 else .02
                    tick = frame*100_000_000
                    clock.return_value = tick
                    return dict(observed_ns=tick,stamps=[tick-100_000_000,tick],joints=[joints,joints],settling_joints=[])
                class Job(dict):
                    pass
                job = Job(mode=mode,step=2,inputs={"last_motion_receipt":{"sent_ns":0}})
                job.ask = ask
                solver = Mock()
                solver.forward.side_effect = forward
                solver.solve.side_effect = lambda goal,ref,seed,hand: (ref.copy(),None)
                stack.enter_context(patch.object(grasp_path,"grasp_window",return_value=spec))
                stack.enter_context(patch.object(grasp_path,"TablePinocchioIK",return_value=solver))
                stack.enter_context(patch.object(grasp_path.taught_replay,"load",return_value=(None,teaching,None,None)))
                stack.enter_context(patch.object(grasp_path.taught_replay,"start_command",return_value=teaching[5]))
                stack.enter_context(patch.object(grasp_path.RemoteMotion,"for_skill",return_value=motion))
                stack.enter_context(patch.object(grasp_path,"step_dir",return_value=directory))
                stack.enter_context(patch.object(artifacts,"step_dir",return_value=directory))
                stack.enter_context(patch.object(grasp_path.preview,"prediction"))
                stack.enter_context(patch.object(grasp_path,"monotonic_ns",clock))
                def predict(*args):
                    path = prediction.copy()
                    if long_path and clock.return_value < 800_000_000:
                        path[7,0] = .01546
                    return path
                def execute():
                    return grasp_path.grasp(job,config,"test",predict,Mock())
                result = execute()
                self.assertTrue(result["termination"]["stationary"])
                self.assertEqual(result["predictions"], 3)
                self.assertEqual(len(sent), 2)
                receipt = result["outputs"]["last_motion_receipt"]
                self.assertEqual(receipt["frame"], 8)
                np.testing.assert_allclose(receipt["command"], sent[-1]*.9)
                if mode == "live":
                    self.assertTrue(result["termination"]["warning"])
                    self.assertGreaterEqual(result["termination"]["dwell_ns"], 200_000_000)
                    with np.load(directory/"predictions.npz", allow_pickle=False) as predictions:
                        self.assertTrue(np.isnan(predictions["distance_m"]).all())
                    if long_path:
                        self.assertAlmostEqual(motion.begin_waypoint.call_args_list[0].args[-1], .8)
                        self.assertFalse(motion.waypoint_receipt.call_args_list[0].kwargs.get("cut",False))
                else:
                    self.assertEqual(result["termination"]["observed_frame"], 7)
                self.assertEqual(motion.waypoint_receipt.call_args.kwargs.get("cut", False), not long_path)
                for target in sent:
                    np.testing.assert_array_equal(target,teaching[6])
