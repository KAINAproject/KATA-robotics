import base64
import json
from pathlib import Path
import tempfile
import time
import unittest
from uuid import uuid4

import cv2
import numpy as np
from policies.common.shared_memory import GLOBAL_HEADER, SLOT_HEADER, MAGIC, VERSION

from kata.foxglove_clouds import latest_cloud
from kata.foxglove_scene import RunView


class OperatorSceneTest(unittest.TestCase):
    def test_bowl_snapshot_matches_sample_and_expires(self):
        from kata.trajectory.preview import bowl_cloud
        from kata.foxglove_clouds import bowl_snapshot
        run = dict(run_id=str(uuid4()), state="running", step=4)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / run["run_id"] / "step-4"
            directory.mkdir(parents=True)
            for age in (0, 700_000_000):
                bowl_cloud(directory, "right", time.monotonic_ns() - age,
                           np.array([[.01, 0, 0], [-.01, 0, 0]]), np.array([True, False]),
                           np.array([.3, -.2, -.4]), np.eye(3), 107, 100, 2, 3, True)
                packet = bowl_snapshot(run, Path(tmp))
                if age:
                    self.assertIsNone(packet)
                    continue
                self.assertEqual(packet["bowl"]["hand_points"], 107)
                self.assertEqual(packet["bowl"]["streak"], 2)
                self.assertEqual(base64.b64decode(packet["cloud"]["rgb"]), bytes([40,202,255,255,132,24]))
                xyz = np.frombuffer(base64.b64decode(packet["cloud"]["xyz_mm_le"]), "<i2")
                np.testing.assert_array_equal(xyz, [310,-200,-400,290,-200,-400])
                self.assertIsNone(bowl_snapshot(dict(run, state="stopped"), Path(tmp)))
                self.assertIsNone(bowl_snapshot(dict(run, step=5), Path(tmp)))

    def test_live_convergence_on_parent_and_terminal_row(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from kata.trajectory import preview
        with tempfile.TemporaryDirectory() as tmp:
            run = dict(run_id=str(uuid4()), step=12, state="running", mode="live")
            view = RunView({}, None, {}, Path(tmp))
            view.reset(run["run_id"])
            view.directory.mkdir()
            motion = SimpleNamespace(job=run)
            parent = dict(step=12, skill="replay-taught-section", parent=None, started_at_ms=1,
                          state="running", task_name="右手で茶巾を茶碗に置く")
            view.calls = {"p": parent, "c": dict(parent, parent="p")}
            with patch.object(preview, "run_dir", return_value=view.directory):
                preview.convergence(motion, 1, .02088, .02)
                preview.convergence(motion, 100_000_000, .0204, .02)
                rows = view.skill_calls(run)
                self.assertIn("収束誤差 20.9 mm／許容 20.0 mm", rows[0]["task_name"])
                self.assertEqual(rows[1]["task_name"], parent["task_name"])
                preview.convergence(motion, 100_000_001, .0196, .02)
                self.assertIn("収束誤差 19.6 mm", view.skill_calls(run)[0]["task_name"])
                preview.convergence(motion, 100_000_002, .01779, .02, final=True)
            parent["state"] = "return"
            for _ in range(2):
                title = view.skill_calls(dict(run, state="complete"))[0]["task_name"]
                self.assertEqual(title, "右手で茶巾を茶碗に置く（収束誤差 17.8 mm／許容 20.0 mm）")
            view.reset(str(uuid4()))
            view.calls = {"p": parent}
            self.assertEqual(view.skill_calls(run)[0]["task_name"], parent["task_name"])

    def test_dp3_title_only_during_active_parent_call(self):
        rid = str(uuid4())
        run = dict(run_id=rid, state="running", step=4, skill="replay-taught-section")
        start = dict(run_id=rid, step=4, phase="dp3", event="dp3_started")
        view = RunView({}, None, {})
        view.reset(rid)
        for name in ("左手でやかんを掴む", "右手で茶巾を掴む", "右手で茶筅を掴む", "右手で棗を掴む"):
            parent = dict(parent=None, step=4, started_at_ms=1, skill=run["skill"], state="running", task_name=name)
            view.calls = {"p": parent, "child": dict(parent, parent="p")}
            for _ in range(2):
                rows = view.skill_calls(run, recognition_log=[start])
                self.assertEqual(rows[0]["task_name"], name + "（AI補正中）")
                self.assertEqual(rows[1]["task_name"], name)
            for log in ([], [dict(start, step=3)], [start, dict(start, event="dp3_ended")]):
                self.assertEqual(view.skill_calls(run, recognition_log=log)[0]["task_name"], name)
            stopped = view.skill_calls(dict(run, state="stopped"), recognition_log=[start])
            self.assertEqual(stopped[0]["task_name"], name)


    def test_failed_check_in_older_history_does_not_mark_successful_recognition_as_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            rid = str(uuid4())
            directory = Path(tmp) / rid
            directory.mkdir()
            with (directory / "skill-calls.jsonl").open("w") as log:
                for step, skill in enumerate(("observe-initial-tools", "check-motion-plan"), 1):
                    for event in ("call", "return"):
                        print(json.dumps(dict(id=skill, parent=None, skill=skill, step=step, service="test",
                                              monotonic_ns=step, event=event)), file=log)
            ref = dict(ee_frame="root", anchors=dict(table=np.eye(4).tolist()), commands_rad=[[0.]])
            view = RunView(ref, None, {}, Path(tmp))
            run = dict(run_id=rid, state="error", skill="observe-initial-tools", error=dict(code="motion_preflight_failed"),
                       preflight=dict(state="failed", message="所作15　建水が補正範囲外"))
            for _ in range(2):
                view.update(run)
                self.assertEqual(view.calls["observe-initial-tools"]["state"], "return")
                self.assertEqual(view.calls["check-motion-plan"]["state"], "error")
                self.assertEqual(view.calls["check-motion-plan"]["error"], run["preflight"]["message"])

    def test_reads_latest_committed_xyz_from_read_only_camera_ring(self):
        width = height = 2
        count = width * height
        calibration = json.dumps({"point_cloud_frame":"d435_color_optical_frame"}).encode()
        bgr = np.array([[[0,0,0],[75,75,75]],[[150,150,150],[215,215,215]]], np.uint8)
        jpeg = cv2.imencode(".jpg", bgr)[1].tobytes()
        slot_bytes = SLOT_HEADER.size + 12*count + len(jpeg) + len(calibration)
        data = bytearray(GLOBAL_HEADER.size + 2*slot_bytes)
        GLOBAL_HEADER.pack_into(data, 0, MAGIC, VERSION, 2, SLOT_HEADER.size, slot_bytes, count, len(jpeg), 0, len(calibration), 42)
        def update(slot, counter, seq, xyz, clock):
            offset = GLOBAL_HEADER.size + slot*slot_bytes
            SLOT_HEADER.pack_into(data, offset, counter,seq, 1000+seq,clock,0,0, count,len(jpeg),0,len(calibration),
                                  width,height,0,.001,0)
            start = offset + SLOT_HEADER.size
            data[start:start+12*count] = np.broadcast_to(xyz,(count,3)).astype("<f4").tobytes()
            data[start+12*count:offset+slot_bytes] = jpeg+calibration
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"kaina_d435_frames"
            mount = np.eye(4)
            mount[:3,3] = [.25,0,-.5]
            table = np.eye(4)
            table[:3,3] = [.35,.2,.45]
            update(0, 2, 1, [.1,.2,1.], time.monotonic_ns())
            update(1, 3, 2, [.2,.3,1.], time.monotonic_ns())
            path.write_bytes(data)
            first, packet = latest_cloud(path, mount, table, None)
            self.assertEqual((first[:2], packet["timestamp_ns"]), ((42,1), "1001"))
            xyz = np.frombuffer(base64.b64decode(packet["cloud"]["xyz_mm_le"]), "<i2").reshape(-1,3)
            np.testing.assert_array_equal(xyz[0], [350,200,500])
            self.assertEqual(latest_cloud(path, mount, table, first), (first,None))
            update(1, 4, 2, [.2,.3,1.], time.monotonic_ns())
            path.write_bytes(data)
            second, next_frame = latest_cloud(path, mount, table, first)
            self.assertNotEqual(next_frame["cloud"]["xyz_mm_le"], packet["cloud"]["xyz_mm_le"])
            self.assertEqual(second[:2], (42,2))
            # Same camera frame, new table pose. A 90° yaw swaps its long and short axes.
            table[:3,3] = [.45,.71,.50]
            third, kept = latest_cloud(path, mount, table, second)
            self.assertEqual(kept["cloud"]["count"], 4)
            table[:2,:2] = [[0,-1],[1,0]]
            _, empty = latest_cloud(path, mount, table, third)
            self.assertEqual(empty["cloud"], {"count":0, "xyz_mm_le":"", "rgb":""})
            # Pitch the top upright so that +X in root is height above the surface.
            table[:3,:3] = [[0,0,1],[0,1,0],[-1,0,0]]
            table[:3,3] = [.2,.3,.5]
            self.assertEqual(latest_cloud(path, mount, table, None)[1]["cloud"]["count"], 4)
            table[0,3] = .51
            self.assertEqual(latest_cloud(path, mount, table, None)[1]["cloud"]["count"], 0)
            table[0,3] = .09
            self.assertEqual(latest_cloud(path, mount, table, None)[1]["cloud"]["count"], 0)
            update(1, 6, 3, [[.1,.2,1.],[1.,.2,1.],[.1,.2,.95],[.1,.2,.3]], time.monotonic_ns())
            path.write_bytes(data)
            table = np.eye(4)
            table[:3,3] = [.35,.2,.45]
            _, mixed = latest_cloud(path, mount, table, None)
            rgb = cv2.imdecode(np.frombuffer(jpeg,np.uint8), cv2.IMREAD_COLOR)[:,:,::-1].reshape(-1,3)
            self.assertEqual(mixed["cloud"]["count"], 2)
            self.assertEqual(base64.b64decode(mixed["cloud"]["rgb"]), rgb[[0,2]].tobytes())
            update(1, 6, 3, [.2,.3,1.], time.monotonic_ns()-1_000_000_000)
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "新しい撮影"):
                latest_cloud(path, mount, table, second)

    def test_only_remaining_section_or_current_prediction_is_visible(self):
        class Solver:
            def forward(self, q):
                poses = np.stack([np.eye(4),np.eye(4)])
                poses[:,0,3] = q[0]
                return poses
        ref = dict(anchors={"table":np.eye(4).tolist()}, ee_frame="root", commands_rad=[[0]])
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            rid = str(uuid4())
            current = runs/rid/"step-3"
            current.mkdir(parents=True)
            q = np.arange(6.).reshape(-1,1)
            np.savez(current/"operator-section.npz", segment_id="s", commands=q, times=q[:,0], first_frame=20)
            run = dict(run_id=rid, state="running", skill="replay-taught-section", step=3)
            view = RunView(ref, Solver(), {"grasp-kettle-dp":{"service":"trajectory/wrist-dp"}}, runs)
            self.assertEqual(len(view.update(run)["plan"]), 6)
            with (current.parent/"robot-io.jsonl").open("w") as sink:
                sink.write(json.dumps(dict(segment_id="s", elapsed=2.5, command=[2.5], measured=[2.4]))+"\n")
            plan = view.update(run)["plan"]
            self.assertEqual([p[0][0] for p in plan], [2.5,3.,4.,5.])
            self.assertEqual(view.reference_frame, 22.5)
            start = dict(run_id=rid, step=3, phase="dp3", event="dp3_started")
            events = [start]
            self.assertEqual(view.update(run, recognition_log=events)["plan"], [])
            path = current / "operator-prediction.json"
            for side in ("left", "right"):
                prediction = dict(side=side, points=[[i/100, 0, 0] for i in range(16)], timestamp_ns="123")
                path.write_text(json.dumps(prediction))
                scene = view.update(run, recognition_log=events)
                self.assertEqual(scene["prediction"], prediction)
                self.assertEqual(scene["plan"], [])
            for stale in ([], [dict(start, step=2)], [dict(start, run_id=str(uuid4()))],
                          [start, dict(start, event="dp3_ended")]):
                scene = view.update(run, recognition_log=stale)
                self.assertIsNone(scene["prediction"])
                self.assertEqual(scene["plan"], plan)
            self.assertIsNone(view.update(dict(run, state="stopped"), recognition_log=events)["prediction"])
            dp = current.parent/"step-4"
            dp.mkdir()
            run.update(skill="grasp-kettle-dp",step=4)
            self.assertEqual(view.update(run)["plan"], [])
            self.assertIsNone(view.update(run)["prediction"])
            for t in (1,2):
                points = [[0,0,0],[0,1,t]]
                (dp/"operator-prediction.json").write_text(json.dumps(dict(side="left", points=points, timestamp_ns=str(t))))
                self.assertEqual(view.update(run)["prediction"]["points"], points)
            for state in ("stopping","stopped","error","complete"):
                scene = view.update(dict(run, state=state))
                self.assertEqual(scene["plan"], [])
                self.assertIsNone(scene["prediction"])

    def test_ik_endpoint_is_paired_with_its_segment_and_separate_from_sent_and_measured(self):
        class Solver:
            def forward(self, q):
                poses = np.stack([np.eye(4), np.eye(4)])
                poses[:, 0, 3] = q
                return poses
        ref = dict(anchors={"table": np.eye(4).tolist()}, ee_frame="root", commands_rad=[[0, 0]])
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            rid = str(uuid4())
            directory = runs / rid / "step-4"
            directory.mkdir(parents=True)
            view = RunView(ref, Solver(), {"dp": {"service": "trajectory/wrist-dp"}}, runs)
            run = dict(run_id=rid, state="running", skill="dp", step=4)
            ik = dict(segment_id="new", side="left", target_xyz_m=[.301, 0, 0], joints=[0, .3],
                      tracking_tolerance_m=.020)
            (directory / "ik-commands.jsonl").write_text(json.dumps(ik) + "\n")
            journal = directory.parent / "robot-io.jsonl"
            def sample(segment):
                with journal.open("a") as sink:
                    sink.write(json.dumps(dict(segment_id=segment, command=[0, .25], measured=[0, .21],
                                               monotonic_ns="200", measured_ns="180")) + "\n")
            sample("old")
            self.assertIsNone(view.update(run)["ik_command"])
            sample("new")
            data = view.update(run)
            self.assertEqual(data["ik_command"]["command_xyz_m"], [.3, 0, 0])
            self.assertAlmostEqual(data["ik_command"]["position_error_m"], .001)
            self.assertEqual(data["ik_command"]["tracking_tolerance_m"], .020)
            self.assertEqual(data["targets"][1], [.25, 0, 0])
            self.assertEqual(data["measured_ee"][1], [.21, 0, 0])
            self.assertEqual((data["command_monotonic_ns"], data["measured_monotonic_ns"]), ("200", "180"))
            self.assertEqual(view.update(dict(run, state="stopped"))["ik_command"], data["ik_command"])
            self.assertIsNone(view.update(dict(run, step=5))["ik_command"])
            self.assertIsNone(view.update(dict(run, run_id=str(uuid4())))["ik_command"])
