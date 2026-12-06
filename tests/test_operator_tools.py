import gzip
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np

from kata.foxglove_tools import OperatorTools
from kata.object_timeline import RecordedTools
from kata.tool_tracking import ToolTracks
from kata.tool_pose import ToolPoseEstimator, equivalent_rotation
from scipy.spatial.transform import Rotation


class ToolPositionTest(unittest.TestCase):
    def test_grasp_occlusion_release_and_independent_objects(self):
        spec = {"label":"茶碗", "size_m":[.11,.11,.05]}
        t = ToolTracks({"tea_bowl":spec, "kettle":{**spec,"label":"やかん"}})
        hand = np.eye(4)
        cup = np.array([.04,.01,.02])
        kettle = np.array([.4,.1,.1])
        t.update({"tea_bowl":cup, "kettle":kettle}, 10, {"right":hand}, {"tea_bowl":"right"})
        t.update({}, 20, {"right":hand}, {"tea_bowl":"right"})
        hand[:3,3] = [.1,.1,.1]
        out = {o["id"]:o for o in t.update({}, 30, {"right":hand}, {"tea_bowl":"right"})}
        np.testing.assert_allclose(out["tea_bowl"]["position_m"], cup+hand[:3,3])
        self.assertEqual(out["tea_bowl"]["position_source"],"hand_estimate")
        self.assertEqual(out["kettle"]["position_source"],"last_seen")
        self.assertEqual(out["kettle"]["observed_ns"],"10")
        new = cup+hand[:3,3]+.008
        t.update({"tea_bowl":new}, 40, {"right":hand}, {})
        hand[:3,3] += .1
        out = {o["id"]:o for o in t.update({}, 50, {"right":hand}, {})}
        np.testing.assert_allclose(out["tea_bowl"]["position_m"], new)
        self.assertEqual(out["tea_bowl"]["position_source"],"last_seen")
        self.assertEqual(ToolTracks(t.catalog).update({}, 60, {"right":hand}, {"tea_bowl":"right"}), [])

    def test_known_mesh_pose_comes_from_shape_and_does_not_need_translation(self):
        directory = Path(__file__).resolve().parents[1]/"library/operator-tools"
        estimator = ToolPoseEstimator(directory, json.loads((directory/"catalog.json").read_bytes()))
        model = estimator.models["kettle"]
        t = np.array([.32, -.17, .26])
        angle = Rotation.from_euler("zyx",[60,6,-3], degrees=True)
        rng = np.random.default_rng(21)
        points = angle.apply(model.points[::2]) + t + rng.normal(0,.0004,(512,3))
        fit = model.fit(points, t, np.eye(4), angle.apply(model.spout_axis))
        actual = Rotation.from_quat(fit["orientation_xyzw"])
        self.assertLess((actual.inv()*angle).magnitude(), np.deg2rad(8))
        self.assertLess(np.linalg.norm(np.asarray(fit["position_m"])-t), .004)
        self.assertEqual(fit["orientation_constraint"], "full")
        self.assertIsNone(model.fit(points[:6], t, np.eye(4)))

    def test_occluded_cup_keeps_rigid_grasp_rotation_and_releases(self):
        spec = {"label":"茶碗", "size_m":[.11,.11,.05], "yaw_symmetry_order":0}
        tr = ToolTracks({"tea_bowl":spec})
        p = np.array([.06, .01, 0])
        start = Rotation.from_euler("z",.5)
        fit = dict(orientation_xyzw=start.as_quat(), orientation_constraint="axis_only",
                   method="rim_fit", fit_rmse_m=.002)
        obj, = tr.update({"tea_bowl":p}, 10, {}, {}, poses={"tea_bowl":fit})
        self.assertEqual(obj["orientation_observed_ns"], "10")
        hand = np.eye(4)
        tr.update({}, 20, {"left":hand}, {"tea_bowl":"left"})
        tr.update({}, 25, {}, {"tea_bowl":"left"})  # one feedback sample missing
        change = Rotation.from_euler("xyz",[.3,-.6,.2])
        hand[:3,:3] = change.as_matrix()
        obj, = tr.update({}, 30, {"left":hand}, {"tea_bowl":"left"})
        self.assertEqual(obj["orientation_source"],"hand_estimate")
        self.assertEqual(obj["orientation_constraint"],"axis_only")
        self.assertEqual(obj["orientation_observed_ns"], "10")
        got = Rotation.from_quat(obj["orientation_xyzw"]).as_matrix()
        np.testing.assert_allclose(got, (change*start).as_matrix(), atol=2e-7)
        obj, = tr.update({}, 40, {}, {})
        self.assertEqual(obj["orientation_source"], "last_estimate")
        # Rotation about a bowl's own axis cannot be recovered from depth.
        rolled = got @ Rotation.from_euler("z", 2).as_matrix()
        np.testing.assert_allclose(equivalent_rotation(rolled, got, 0), got, atol=2e-7)

    def test_live_camera_keeps_tools_between_runs_and_forgets_them_on_camera_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"operator-tools").mkdir()
            (root/"operator-tools/catalog.json").write_text(json.dumps({"tea_bowl":{"label":"茶碗","size_m":[.1]*3}}))
            v = OperatorTools({"ee_frame":"robot"}, None, root, root, root)
            ch = Mock()
            run = dict(run_id="a",task="unknown",state="running")
            path = root/"kata-tool-observations.json"
            def sample(session, seq, centers):
                path.write_text(json.dumps(dict(session=session,sequence=seq,centers=centers,
                                                monotonic_ns=str(time.monotonic_ns()),timestamp_ns=str(time.time_ns()))))
                v.poll(ch,run,"live",{})
                return ch.log.call_args.args[0]["objects"]
            self.assertEqual(sample("1","1",{"tea_bowl":[.4,.02,-.4]})[0]["position_source"],"observed")
            self.assertEqual(sample("1","2",{})[0]["position_source"],"last_seen")
            self.assertEqual(sample("2","1",{}),[])
            new_stamp=str(time.time_ns())
            anchor=dict(run_id="a",mode="live",session="2",timestamp_ns=new_stamp,objects=[
                dict(id="handover_cup",label="カップ",position_m=[.45,0,-.4])])
            v.poll(ch,run,"live",{},anchor)
            self.assertEqual(ch.log.call_args.args[0]["objects"][0]["id"],"tea_bowl")
            run["run_id"]="b"
            v.poll(ch,run,"live",{},anchor)
            carried = ch.log.call_args.args[0]["objects"]
            self.assertEqual([(o["id"], o["position_source"]) for o in carried], [("tea_bowl", "last_seen")])
            self.assertEqual(sample("3","1",{}), [])
            v.poll(ch,run,"live",{},anchor)
            self.assertEqual(ch.log.call_args.args[0]["objects"], [])

    def test_recorded_seek_uses_only_objects_known_at_that_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            meta=dict(task="tea",origin_ns=1_000_000_000,fps=10,session="test")
            with ZipFile(root/"tea.zip","w") as z:
                z.writestr("index.json", json.dumps(dict(meta, images={"d435": {"stamps": [1000000000]}})))
            with gzip.open(root/"tea.tracks.json.gz","wt") as f:
                json.dump(dict(recording=meta, samples=[["1000000000",[]],["1200000000",[{"id":"kettle"}]]]),f)
            r=RecordedTools("tea",root,root)
            self.assertEqual(r.sample(2)["objects"],[{"id":"kettle"}])
            self.assertEqual(r.sample(0)["objects"],[])
            self.assertIsNone(r.sample(12))

    def test_tracks_ignore_only_the_jpeg_index_when_matching_the_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(task="tea", session="session-1", episode=6, origin_ns=1000, fps=10,
                        frame="robot", calibration={"depth_scale": .001}, manifest_sha256="manifest", parts=["part"])
            stored = dict(meta, images={"right": {"stamps": [1000]}})
            with gzip.open(root / "tea.tracks.json.gz", "wt") as f:
                json.dump(dict(recording=stored, samples=[["1000", []]]), f)

            def load(changes):
                with ZipFile(root / "tea.zip", "w") as z:
                    z.writestr("index.json", json.dumps({**meta, **changes}))
                return RecordedTools("tea", root, root)

            for index in ({}, {"images": {"left": {"stamps": [1010]}}}):
                self.assertEqual(load(index).sample(0)["timestamp_ns"], "1000")
            for key, value in dict(task="other", session="other", episode=7, origin_ns=1010, fps=5,
                                   frame="world", calibration={"depth_scale": .01},
                                   manifest_sha256="other", parts=["other"]).items():
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "教示が一致しません"):
                    load({key: value})
