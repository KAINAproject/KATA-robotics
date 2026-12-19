import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
import numpy as np

from kata.foxglove_observations import OperatorObservations
from kata.operator_observation import observation, publish_cup_mask


class OperatorObservationTest(TestCase):
    def test_native_d435_cup_mask_keeps_detector_cells_and_capture_time(self):
        selected = np.zeros((3, 4), bool)
        selected[1, 1] = selected[-1, -1] = True
        frame = dict(height=5, width=7, timestamp_ns=1_234_567_890)
        expected = np.zeros((5, 7), np.uint8)
        expected[2:4, 2:4] = expected[-1, -1] = 255
        with TemporaryDirectory() as tmp, patch("kata.operator_observation.run_dir", return_value=Path(tmp)):
            for cells, pixels in ((selected, expected), (None, np.zeros_like(expected))):
                publish_cup_mask({}, frame, cells)
                packet = json.loads((Path(tmp)/"operator-d435-cup-mask.json").read_bytes())
                self.assertEqual(packet["timestamp_ns"], frame["timestamp_ns"])
                self.assertEqual(packet["frame_id"], "d435_color_optical_frame")
                png = np.frombuffer(base64.b64decode(packet["png"]), np.uint8)
                np.testing.assert_array_equal(cv2.imdecode(png, cv2.IMREAD_UNCHANGED), pixels)
                frame["timestamp_ns"] += 100_000_000

    def test_rgbd_and_recognition_share_robot_coordinates(self):
        bgr = np.zeros((16,16,3),np.uint8)
        bgr[:]=[17,38,201]
        depth=np.full((16,16),1000,"<u2")
        depth[0,0]=0
        frame=dict(width=16,height=16,depth_stride=32,depth_scale=.001,depth_z16=depth.tobytes(),
                   color=cv2.imencode(".png",bgr)[1].tobytes(),sequence=3,timestamp_ns=123456789,
                   calibration=dict(recorded_depth_alignment="color",
                                    color_intrinsics=dict(width=16,height=16,fx=8,fy=8,ppx=8,ppy=8)))
        mount=np.eye(4)
        mount[:3,3]=[.5,0,-.25]
        anchors={"right_cup":np.eye(4)}
        anchors["right_cup"][:3,3]=[.5,0,.75]
        quality={"right_cup":{"bounds":[[.49,-.01,.74],[.51,.01,.76]]}}
        data=observation(frame,mount,"robot",(anchors,quality),False)
        pts=np.frombuffer(base64.b64decode(data["cloud"]["xyz_mm_le"]),"<i2").reshape(-1,3)/1000
        rgb=np.frombuffer(base64.b64decode(data["cloud"]["rgb"]),np.uint8).reshape(-1,3)
        self.assertEqual(data["cloud"]["count"],3)
        np.testing.assert_allclose(pts[-1],data["objects"][0]["position_m"])
        np.testing.assert_array_equal(rgb[-1],[201,38,17])
        self.assertEqual(data["timestamp_ns"],"123456789")
        missing=observation(frame,mount,"robot",None,False)
        self.assertEqual(missing["objects"],[])
        self.assertEqual(missing["cloud"],data["cloud"])

    def test_new_run_clears_previous_detections_and_cloud(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            rid=str(uuid4())
            directory=root/rid
            (directory/"step-1").mkdir(parents=True)
            (directory/"latest-observation.json").write_text(json.dumps(dict(step=1)))
            (directory/"step-1/operator-observation.json").write_text(json.dumps(dict(cloud={"count":4},objects=[{"id":"right_cup"}])))
            channel=Mock()
            view=OperatorObservations(root,root)
            view.poll(channel,{"run_id":rid},"live")
            self.assertEqual(channel.log.call_args.args[0]["objects"],[{"id":"right_cup"}])
            self.assertNotIn("cloud",channel.log.call_args.args[0])
            view.poll(channel,{"run_id":str(uuid4())},"live")
            latest=channel.log.call_args.args[0]
            self.assertEqual(latest["objects"],[])
            self.assertNotIn("cloud", latest)

    def test_other_recording_does_not_show_the_old_cup_cloud(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "initial.json").write_text(json.dumps({"objects":[{"id":"right_cup"}]}))
            view = OperatorObservations(root, root)
            channel = Mock()
            view.poll(channel, {"run_id":str(uuid4()), "task":"sadocomplete", "state":"running"}, "recorded")
            self.assertEqual(channel.log.call_args.args[0]["objects"], [])
