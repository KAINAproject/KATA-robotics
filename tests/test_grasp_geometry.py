import json
from pathlib import Path
import unittest

from kata.grasp_geometry import GraspConvergence, first_entry, grasp_windows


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

    def test_slow_approach_crossing_and_single_observation_cannot_finish(self):
        for t in (0, 100, 200):
            self.assertFalse(self.sample(t, x=.02)["converged"])
        self.assertFalse(self.sample(300, x=.005)["converged"])
        self.assertFalse(self.sample(400, x=.006)["converged"])
        self.assertFalse(self.sample(500)["converged"])
        self.assertEqual(self.sample(600, step=.00501)["samples"], 2)
        self.assertTrue(self.sample(700, x=.005)["converged"])
        self.assertFalse(self.sample(800, x=.005, step=.00501)["converged"])
        last = self.sample(900, x=.005)
        self.assertTrue(last["converged"])
        self.assertEqual((last["samples"],last["dwell_ns"]), (3,200_000_000))

    def test_prediction_uses_current_step_and_settling_uses_all_measured_samples(self):
        self.sample(0, x=.02)
        self.gate.observe(70_000_000,(0.,0.,0.))
        self.assertFalse(self.sample(100,step=.012)["converged"])
        self.gate.observe(160_000_000,(.001,0.,0.))
        self.assertFalse(self.sample(200,step=.006)["converged"])
        self.assertTrue(self.sample(275,step=.005)["converged"])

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

    def test_four_teaching_approaches_reach_the_measured_grasp(self):
        root = Path(__file__).resolve().parents[1]
        library = Path("/kata/library") if Path("/kata/library").is_dir() else root/"library"
        bundle = Path("/sadocomplete") if Path("/sadocomplete").is_dir() else root/"assets/sadocomplete"
        config = json.loads((library/"profiles/sadocomplete.json").read_bytes())
        windows = grasp_windows(config, bundle)
        self.assertEqual({k:(s["start_frame"],s["grasp_frame"]) for k,s in windows.items()},
                         {"right-cup":(61,110),"kettle":(419,520),"left-cup":(871,950),"chakin":(1369,1420)})
        for spec in windows.values():
            self.assertLess(spec["start_frame"],spec["preclosure_frame"])
            self.assertEqual(spec["end_frame"],spec["grasp_frame"])
            self.assertLess(spec["end_frame"],spec["recorded_until_frame"])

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
                modules.skill_once(service,job)
            service.handle.assert_not_called()

    def test_recorded_skill_waits_beyond_reference_boundary_and_hands_off_last_receipt(self):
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
        from kata.detection import GraspNotConverged

        spec = dict(side="right",policy="grasp_path",start_frame=5,end_frame=8,preclosure_frame=6,
                    grasp_frame=8,recorded_until_frame=10,grasp_xyz_m=[0,0,0],checkpoint_sha256="model")
        config = dict(grasps={"test":spec},grasp_control=self.rules,reference={"fps":10},ik={})
        teaching = np.repeat(np.arange(15)[:,None]*.01,38,axis=1)
        prediction = np.zeros((10,6))
        prediction[0,0] = .001
        def forward(q):
            poses = np.stack([np.eye(4),np.eye(4)])
            poses[0,0,3] = q[0]
            return poses
        for near in (False,True):
            with self.subTest(near=near), TemporaryDirectory() as temp, ExitStack() as stack:
                directory = Path(temp)
                motion = Mock()
                sent = []
                def begin(label,start,goal,period):
                    sent.append(goal.copy())
                    return len(sent)-1
                motion.begin_waypoint.side_effect = begin
                motion.waypoint_receipt.side_effect = lambda i,**kw: dict(command=(sent[i]*.9).tolist(), sent_ns=i+1)
                def ask(op, target, frame, after_ns):
                    joints = np.zeros(38)
                    joints[0] = 0. if near and frame >= 8 else .02
                    tick = frame*100_000_000
                    return dict(observed_ns=tick,stamps=[tick-100_000_000,tick],joints=[joints,joints],settling_joints=[])
                class Job(dict):
                    pass
                job = Job(mode="recorded",step=2)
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
                def execute():
                    return grasp_path.grasp(job,config,"test",lambda *args:prediction,Mock())
                if near:
                    result = execute()
                    self.assertEqual(result["termination"]["observed_frame"],10)
                    self.assertEqual(result["predictions"],6)
                    self.assertEqual(len(sent),5)
                    receipt = result["outputs"]["last_motion_receipt"]
                    self.assertEqual(receipt["frame"],8)
                    np.testing.assert_allclose(receipt["command"],sent[-1]*.9)
                else:
                    with self.assertRaises(GraspNotConverged):
                        execute()
                    self.assertFalse((directory/"boundary.json").exists())
                    self.assertEqual(len(sent),6)
                self.assertTrue(motion.waypoint_receipt.call_args.kwargs["cut"])
                for target in sent:
                    np.testing.assert_array_equal(target,teaching[6])
