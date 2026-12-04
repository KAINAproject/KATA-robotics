"""Run the live cup acquisition path against a synthetic table across two containers."""
import sys
import time


def publish_table():
    from io import BytesIO
    from pathlib import Path
    import json

    import numpy as np
    from PIL import Image
    from shared_memory import SharedMemoryFrameStore

    width, height = 1280, 720
    intrinsics = dict(width=width, height=height, fx=680, fy=680, ppx=width / 2, ppy=height / 2)
    calibration = dict(source="d435", recorded_depth_alignment="color", color_intrinsics=intrinsics,
                       point_cloud_frame="d435_color_optical_frame")
    camera = json.loads(Path("/fixtures/d435_mount.json").read_text())["camera"]
    # Intersect each optical ray with the empty horizontal tabletop at -0.43 m in the robot frame.
    pitch = np.deg2rad(camera["downDeg"])
    vertical = (np.arange(height) - intrinsics["ppy"]) / intrinsics["fy"]
    distance = (camera["position"][2] + .43) / (np.sin(pitch) + np.cos(pitch) * vertical)
    depth = np.broadcast_to(np.rint(distance[:, None] * 1000), (height, width)).astype(np.uint16)
    color = BytesIO()
    Image.new("RGB", (width, height), (200, 200, 200)).save(color, format="JPEG")
    store = SharedMemoryFrameStore("kaina_d435_frames", width * height, create=True, ring_slots=16)
    try:
        while True:
            store.write(np.empty((0, 3), np.float32), color.getvalue(), depth, calibration, width, height)
            time.sleep(1 / 30)
    finally:
        store.close(unlink=True)


def check_live_acquisition():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from uuid import uuid4

    from kata.anchor import run_step
    from kata.tasks import TaskRunner
    from kaina_policy.integrations.zenoh import Ros2CdrZenohAdapter

    with TemporaryDirectory() as output, patch.object(Ros2CdrZenohAdapter, "start") as connect:
        runner = TaskRunner(Path("/kata/library"), Path(output), "live", run_step)
        try:
            runner.start("sadocupyakan-v2", "start", str(uuid4()))
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                run = runner.status()["run"]
                if run["state"] != "running":
                    break
                time.sleep(.02)
            assert run["state"] == "error", run
            assert run["error"] == dict(code="target_not_detected", source="D435", attempts=3), run
            connect.assert_not_called()
            print("D435 camera ring: live task stopped after 3 fresh empty-table RGB-D frames before opening Zenoh")
        finally:
            runner.close()


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish_table()
    else:
        check_live_acquisition()
