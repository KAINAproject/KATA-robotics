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
