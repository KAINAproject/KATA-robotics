import gzip
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock
from uuid import uuid4
from zipfile import ZipFile

import numpy as np

from kata.foxglove_tools import OperatorTools, floating
from kata.foxglove_scene import RunView
from kata.object_timeline import RecordedTools
from kata.tool_tracking import ToolTracks
from kata.tool_pose import ToolPoseEstimator, equivalent_rotation
from kata.grasp_display import surface_pose
from scipy.spatial.transform import Rotation


class ToolPositionTest(unittest.TestCase):
    def test_live_lid_landmark_keeps_mesh_origin_and_separates_display_only_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = OperatorTools(dict(ee_frame="robot"), Mock(), shm=Path(tmp))
            bridge.last_camera_stamp = "100"
            center = [.45, .06, -.40]
            lid = [.45, .06, -.37]
            obj = dict(id="tea_caddy", label="棗", position_m=center, position_source="observed", observed_ns="100")
            bridge.depth_landmarks = dict(caddy=lid)
            shown = bridge.depth_object(obj)
            self.assertEqual(shown["position_m"], lid)
            np.testing.assert_allclose(np.subtract(lid, shown["model_anchor_m"]), center)
            self.assertIn("丸盆未確認", shown["label"])
            bridge.depth_landmarks["round_tray"] = [.31, 0., -.43]
            self.assertEqual(bridge.depth_object(obj)["label"], "棗")
            bridge.depth_landmarks = {}
            self.assertFalse(bridge.depth_object(obj)["position_recognized"])
            self.assertEqual(bridge.depth_object(dict(obj, position_source="hand_estimate"))["position_m"], center)

    def test_kensui_rim_overrides_conflicting_template_and_rechecks(self):
        lib = Path(__file__).resolve().parents[1] / "library"
        ref = dict(ee_frame="robot", anchors={"table": np.eye(4).tolist()}, commands_rad=[[0.] * 38])
        run = dict(run_id=str(uuid4()), task="sadocompletev3.1", mode="live", state="running", step=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / run["run_id"]
            directory.mkdir()
            bridge = OperatorTools(ref, Mock(), lib, root, root, runs=root)
            view = RunView(ref, Mock(), {}, root)
            channel = Mock()
            for seq in range(1, 9):
                if seq in (1, 5):
                    rim = [.31 + seq * .001, .36, -.37]
                    shot = dict(camera="d435", source="fixed_rgb_plane" if seq == 1 else "fixed_depth",
                                frame="robot", run_id=run["run_id"], target="kensui", landmark="rim_center",
                                side="left", session_id=123, sequence=seq, timestamp_ns=seq, monotonic_ns=seq, xyz_m=rim)
                    (directory / "operator-kensui-grasp.json").write_text(json.dumps(shot))
                bridge.path.write_text(json.dumps(dict(session="123", sequence=seq, timestamp_ns=time.time_ns(),
                    monotonic_ns=time.monotonic_ns(), centers=dict(black_bowl=[.52, -.18, -.3]))))
                view.update(run)
                bridge.poll(channel, run, "live", {}, grasp_shots=view.grasp_shots)
                obj, = channel.log.call_args.args[0]["objects"]
                self.assertEqual((obj["id"], obj["position_m"]), ("black_bowl", rim))
                self.assertEqual(obj["model_anchor_m"], [0., 0., obj["model_size_m"][2] / 2])
                self.assertAlmostEqual(obj["bounds_m"][1][2], rim[2])
                self.assertTrue(obj["position_recognized"])
            bridge.path.write_text(json.dumps(dict(session="123", sequence=9, timestamp_ns=time.time_ns(),
                                                   monotonic_ns=time.monotonic_ns(), centers={})))
            bridge.poll(channel, run, "live", {}, grasp_shots=view.grasp_shots)
            self.assertFalse(channel.log.call_args.args[0]["objects"][0]["position_recognized"])

    def test_grasp_measurements_alone_publish_each_model_and_relocate_the_handover_bowl(self):
        lib = Path(__file__).resolve().parents[1] / "library"
        rid = str(uuid4())
        ref = dict(ee_frame="robot", anchors={"table": np.eye(4).tolist()}, commands_rad=[[0.] * 38])
        run = dict(mode="live", state="running", run_id=rid, task="sadocomplete", selected_action_ids=[12], step=1)
        q = Rotation.from_euler("xyz", [.2, -.3, .71])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / rid
            directory.mkdir()
            bridge = OperatorTools(ref, Mock(), lib, root, root, runs=root)
            view = RunView(ref, Mock(), {}, root)
            channel = Mock()
            stamp = time.time_ns()
            for i, (name, landmark, kind) in enumerate((("bowl", "bowl_center", "axis_only"),
                    ("kettle", "body_center", "full"), ("chakin", "cloth_center", "symmetric"),
                    ("chasen", "whisk_upper_center", "axis_only"))):
                fit = dict(method="depth_axis", orientation_constraint=kind, orientation_xyzw=q.as_quat().tolist())
                if name == "chasen":
                    fit["model_anchor_m"] = [0., 0., .032]
                shot = dict(camera="d435", source="fixed_depth", frame="robot", run_id=rid,
                            side="left" if name == "kettle" else "right", target=name, landmark=landmark,
                            session_id=1, sequence=i + 1, timestamp_ns=stamp + i, monotonic_ns=i + 1,
                            xyz_m=[.5, .15, -.3], quality=dict(display_pose=fit, body_radii_m=[.056,.056,.049]))
                (directory / f"operator-{name}-grasp.json").write_text(json.dumps(shot))
            def objects():
                view.update(run)
                bridge.poll(channel, run, "live", {}, grasp_shots=view.grasp_shots)
                return {o["id"]: o for o in channel.log.call_args.args[0]["objects"]}
            seen = objects()
            self.assertEqual(set(seen), {"kettle", "tea_cloth", "tea_whisk", "tea_bowl"})
            for obj in seen.values():
                np.testing.assert_allclose(Rotation.from_quat(obj["orientation_xyzw"]).as_matrix(), q.as_matrix(), atol=2e-7)
            np.testing.assert_allclose(seen["tea_whisk"]["position_m"], np.array(shot["xyz_m"]) - q.apply([0,0,.032]), atol=.0001)
            move = dict(view.grasp_shots["bowl"], side="left", timestamp_ns=stamp+20, sequence=12, monotonic_ns=20,
                        xyz_m=[.36,-.10,-.36])
            (directory / "operator-bowl-grasp.json").write_text(json.dumps(move))
            self.assertEqual(objects()["tea_bowl"]["position_m"], move["xyz_m"])
            self.assertEqual(len(objects()), 4)

    def test_signed_spout_and_axes_from_the_selected_depth_surface(self):
        lib = Path(__file__).resolve().parents[1] / "library/operator-tools"
        catalog = json.loads((lib/"catalog.json").read_bytes())
        center, plane = np.array([.51,.21,-.35]), dict(normal=[0.,0.,1.], plane_offset=.44)
        rng = np.random.default_rng(19)
        radial = np.linspace(.054, .10, 300)
        spout = np.column_stack((-radial, rng.uniform(-.005,.005,len(radial)), (radial-.06)*.85))
        rotation = Rotation.from_euler("z", 1.17)
        spec = catalog["kettle"]
        def kettle(points):
            return surface_pose("kettle", rotation.apply(points) + center, center, plane, spec, [.056,.056,.049])
        fit = kettle(spout)
        self.assertEqual(fit["orientation_constraint"], "full")
        actual = Rotation.from_quat(fit["orientation_xyzw"]).apply(spec["spout_axis"])
        np.testing.assert_allclose(actual, rotation.apply(spec["spout_axis"]), atol=.015)
        opposite = spout * [-1,-1,1]
        self.assertEqual(kettle(np.concatenate([spout,opposite]))["orientation_constraint"], "ambiguous")
        self.assertEqual(kettle(spout[:15])["orientation_constraint"], "ambiguous")
        angle, height = np.meshgrid(np.linspace(0, 2*np.pi, 24, endpoint=False), np.linspace(-.03,.03,20))
        whisk = np.column_stack((.008*np.cos(angle).ravel(), .008*np.sin(angle).ravel(), height.ravel()))
        tilt = Rotation.from_euler("y", .41)
        fit = surface_pose("tea_whisk", tilt.apply(whisk)+center, center, plane, catalog["tea_whisk"])
        np.testing.assert_allclose(Rotation.from_quat(fit["orientation_xyzw"]).apply([0,0,1]), tilt.apply([0,0,1]), atol=.025)
        self.assertGreater(fit["model_anchor_m"][2], .025)
        spec = catalog["tea_cloth"]
        model = json.loads((lib/"pose-models.json").read_bytes())
        pts = np.asarray(model["models"]["tea_cloth"]["points"]) * model["unit_m"]
        fit = surface_pose("tea_cloth", rotation.apply(pts)+center, center, plane, spec)
        self.assertEqual(fit["orientation_constraint"], "symmetric")
        axis = [*spec["long_axis_xy"], 0.]
        self.assertGreater(abs(Rotation.from_quat(fit["orientation_xyzw"]).apply(axis) @ rotation.apply(axis)), .999)

    def test_grasp_depth_owns_only_the_kettle_until_release(self):
        lib = Path(__file__).resolve().parents[1] / "library"
        reference = dict(ee_frame="robot", anchors={"table": np.eye(4).tolist()}, commands_rad=[[0.] * 38])
        solver = Mock()
        def forward(q):
            palm = np.eye(4)
            palm[:3, :3] = Rotation.from_euler("z", q[3]).as_matrix()
            palm[:3, 3] = q[:3]
            return np.stack([np.eye(4), palm])
        solver.forward.side_effect = forward
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rid = str(uuid4())
            directory = root / rid
            (directory / "step-1").mkdir(parents=True)
            bridge = OperatorTools(reference, solver, lib, root, root, runs=root)
            view = RunView(reference, solver, {}, root)
            channel = Mock()
            run = dict(run_id=rid, task="sadocomplete", mode="live", state="running", selected_action_ids=[3, 4], step=1)
            center = [.553294782, .237785518, -.342805230]
            stamp, mono = time.time_ns(), time.monotonic_ns()
            shot = dict(run_id=rid, frame="robot", camera="d435", source="fixed_depth", target="kettle",
                        landmark="body_center", side="left", timestamp_ns=stamp, monotonic_ns=mono-100_000_000,
                        sequence=20, session_id=123, xyz_m=center, quality=dict(body_radii_m=[.056,.056,.049]))
            def camera(seq, session="123"):
                bridge.path.write_text(json.dumps(dict(session=session, sequence=str(seq), timestamp_ns=str(stamp+seq),
                    monotonic_ns=str(time.monotonic_ns()), centers=dict(kettle=[.24, -.18, -.3], tea_bowl=[.41, 0., -.4]))))
            def objects(frame, shot, **scene):
                bridge.poll(channel, run, "live", dict(reference_frame=frame, **scene), grasp_shots={"kettle": shot})
                return {o["id"]: o for o in channel.log.call_args.args[0]["objects"]}
            camera(21)
            view.update(run)
            self.assertEqual(set(objects(330, view.grasp_shots.get("kettle"))), {"tea_bowl", "kettle"})
            initial_rotation = Rotation.from_euler("yz", [.12, -.73])
            shot["quality"]["display_pose"] = dict(orientation_xyzw=initial_rotation.as_quat().tolist(),
                                                  method="depth_spout", orientation_constraint="full")
            (directory / "operator-kettle-grasp.json").write_text(json.dumps(shot))
            view.update(run)  # approach has not returned a result or sent motion yet
            for wrong in (dict(shot,run_id=str(uuid4())), dict(shot,frame="table"), dict(shot,side="right"),
                          dict(shot,landmark="handle"), dict(shot,session_id=777)):
                self.assertNotIn("landmark", objects(330, wrong)["kettle"])
            kettle = objects(330, view.grasp_shots["kettle"])["kettle"]
            self.assertEqual(kettle["orientation_source"], "last_seen")
            self.assertEqual(kettle["position_m"], center)
            self.assertEqual((kettle["sequence"], kettle["observed_ns"]), ("20", str(stamp)))
            np.testing.assert_allclose(kettle["orientation_xyzw"], initial_rotation.as_quat())
            self.assertLess(kettle["model_anchor_m"][2], -.03)
            camera(22)
            self.assertEqual(objects(496, shot)["kettle"], kettle)

            hidden = dict(shot, timestamp_ns=stamp+23, sequence=23,
                          quality=dict(body_radii_m=[.056,.056,.049], display_pose=dict(
                              orientation_xyzw=[0.,0.,0.,1.], method="table_support", orientation_constraint="ambiguous")))
            obscured = objects(496, hidden)["kettle"]
            self.assertEqual(obscured["orientation_constraint"], "ambiguous")
            np.testing.assert_allclose(obscured["orientation_xyzw"], kettle["orientation_xyzw"])

            # The bridge can join mid-carry. Match the real segment ID and measured joints
            # at the grip, even when both tracked objects and commanded joints disagree.
            (directory / "step-2").mkdir()
            np.savez(directory / "step-2/operator-section.npz", segment_id="lift", first_frame=519,
                     times=np.array([0., .1, .2]))
            def row(seg, t, q):
                return json.dumps(dict(segment_id=seg, elapsed=t, measured=q, command=[0.]*4,
                                       measured_ns=str(mono), monotonic_ns=str(mono+3000))) + "\n"
            start = [.43,.28,-.257,0.]
            end = [.45,.25,-.197,.65]
            (directory / "robot-io.jsonl").write_text(row("other", .1, end) + row("lift", .0, end) + row("lift", .1, start))
            (directory / "step-3").mkdir()
            np.savez(directory / "step-3/operator-section.npz", segment_id="carry", first_frame=530,
                     times=np.arange(240) / 10)
            with (directory / "robot-io.jsonl").open("a") as stream:
                stream.write(row("carry", 8., end))
            run["step"] = 3
            feedback = dict(joint_source="feedback", measured_monotonic_ns=str(time.monotonic_ns()),
                            command_monotonic_ns=str(time.monotonic_ns()), measured=end)
            r = Rotation.from_euler("z", end[3])
            expected = end[:3] + r.apply(np.array(center) - start[:3])
            obj = objects(600, shot, **feedback)["kettle"]
            self.assertEqual(obj["position_source"], "hand_estimate")
            np.testing.assert_allclose(obj["position_m"], expected)
            np.testing.assert_allclose(obj["orientation_xyzw"], (r * initial_rotation).as_quat())
            # A standalone checkbox may go directly home. Those arm measurements do
            # not claim that the kettle moved with the open hand.
            (directory / "step-4").mkdir()
            np.savez(directory / "step-4/operator-section.npz", segment_id="home", first_frame=-1, times=[0., .1])
            with (directory / "robot-io.jsonl").open("a") as stream:
                stream.write(row("home", .1, [.3, -.5, .2, 0.]))
            run["step"] = 4
            home = objects(610, shot, **feedback)["kettle"]
            self.assertEqual(home["position_source"], "last_estimate")
            np.testing.assert_allclose(home["position_m"], expected)
            (directory / "step-5").mkdir()
            np.savez(directory / "step-5/operator-section.npz", segment_id="place", first_frame=769, times=[0., .1])
            with (directory / "robot-io.jsonl").open("a") as stream:
                stream.write(row("place", .1, start))
            run["step"] = 5
            placed = objects(800, shot, **feedback)["kettle"]
            np.testing.assert_allclose(placed["position_m"], center)
            self.assertEqual(placed["position_source"], "last_estimate")
            camera(30, session="456")
            self.assertNotIn("landmark", objects(800, shot, **feedback)["kettle"])
            run.update(run_id=str(uuid4()), step=0)
            self.assertNotIn("landmark", objects(330, shot)["kettle"])
            run.update(run_id=str(uuid4()), selected_action_ids=[4])
            self.assertIn("kettle", objects(530, None))

    def test_body_landmark_matches_the_shipped_metric_mesh(self):
        directory = Path(__file__).resolve().parents[1] / "library/operator-tools"
        spec = json.loads((directory/"catalog.json").read_bytes())["kettle"]
        mesh = json.loads((directory/"pose-models.json").read_bytes())
        points = np.asarray(mesh["models"]["kettle"]["points"]) * mesh["unit_m"]
        # Mid-body surface band omits the flat base, lid and overhead handle.
        walls = points[(points[:, 2] > -.072) & (points[:, 2] < .004)]
        radii = np.array(spec["body_radii_m"])
        residual = np.abs(np.linalg.norm((walls-spec["body_center_m"])/radii, axis=1)-1) * radii.mean()
        self.assertLess(np.quantile(residual, .9), .002)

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

    def test_floating_uses_model_bottom_table_normal_and_grip(self):
        table = np.eye(4)
        table[:3, :3] = Rotation.from_euler("y", .2).as_matrix()
        table[:3, 3] = [.4, 0., -.44]
        rim = dict(id="black_bowl", model_size_m=[.14, .14, .08], model_anchor_m=[0., 0., .04],
                   orientation_xyzw=Rotation.from_matrix(table[:3, :3]).as_quat().tolist())
        for gap in (.0, .079, .081):
            rim["position_m"] = (table[:3, 3] + table[:3, 2] * (.08 + gap)).tolist()
            self.assertEqual(floating(rim, table, {}), gap > .08)
        self.assertFalse(floating(rim, table, {"black_bowl": "left"}))
        self.assertFalse(floating(dict(rim, position_source="hand_estimate"), table, {}))
        self.assertTrue(floating(dict(rim, position_source="last_seen"), table, {}))
        self.assertTrue(floating(dict(id="tea_cloth", position_m=[0.,0.,.13],
                                      bounds_m=[[-.02,-.02,.11],[.02,.02,.15]]), np.eye(4), {}))

    def test_floating_tracks_are_hidden_until_they_return_to_the_table(self):
        lib = Path(__file__).resolve().parents[1] / "library"
        with tempfile.TemporaryDirectory() as tmp:
            bridge = OperatorTools({"ee_frame": "robot"}, None, lib, shm=Path(tmp))
            run = dict(run_id="a", task="unknown", state="running")
            channel = Mock()
            def sample(seq, centers):
                bridge.path.write_text(json.dumps(dict(session="1", sequence=seq, timestamp_ns=time.time_ns(),
                    monotonic_ns=time.monotonic_ns(), centers=centers)))
                bridge.poll(channel, run, "live", {"table": np.eye(4).tolist()})
                return {o["id"]: o["position_recognized"] for o in channel.log.call_args.args[0]["objects"]}
            self.assertEqual(sample(1, {"tea_cloth": [.3,.1,.25], "tea_whisk": [.4,0.,.06]}), {"tea_whisk": True})
            self.assertEqual(sample(2, {}), {"tea_whisk": False})
            for i in range(3, 10):
                visible = sample(i, {"tea_cloth": [.3,.1,.03]})
            self.assertEqual(visible, {"tea_whisk": False, "tea_cloth": True})

    def test_visibility_follows_current_positions_independently_of_heading_and_history(self):
        lib = Path(__file__).resolve().parents[1] / "library"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bridge = OperatorTools({"ee_frame": "robot"}, None, lib, root, root)
            channel = Mock()
            run = dict(run_id=str(uuid4()), task="unknown", state="running")
            stamp = time.time_ns()
            def visible(seq, ids, *, age=0):
                bridge.path.write_text(json.dumps(dict(session="1", sequence=seq, timestamp_ns=stamp+seq,
                    monotonic_ns=time.monotonic_ns()-age, centers={i: [.3, .2, -.4] for i in ids})))
                bridge.poll(channel, run, "live", {})
                return {o["id"] for o in channel.log.call_args.args[0]["objects"] if o["position_recognized"]}
            tools = {"tea_whisk", "tea_cloth", "kettle", "tea_bowl", "black_bowl"}
            self.assertEqual(visible(1, tools), tools)
            self.assertEqual(visible(2, {"tea_cloth"}), {"tea_cloth"})
            self.assertEqual(visible(3, set()), set())
            self.assertEqual(visible(4, tools), tools)
            self.assertEqual(visible(4, tools, age=700_000_000), set())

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
