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
    from kaina_policy.integrations.wrist_cameras import _publish_frame, DEFAULT_SERIALS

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
    gemini = SharedMemoryFrameStore("kaina_gemini336_frames", width * height, create=True, ring_slots=16)
    empty = BytesIO()
    Image.new("RGB",(width,height)).save(empty, format="JPEG")
    blank = empty.getvalue()
    dirs = {side:Path("/dev/shm") / ("kaina-wrist-" + serial) for side,serial in DEFAULT_SERIALS.items()}
    for directory in dirs.values():
        directory.mkdir(exist_ok=True)
    number = 0
    try:
        while True:
            number += 1
            tick, stamp = time.monotonic_ns(), time.time_ns()
            metadata = dict(width=width, height=height, rotation_degrees=180, frame_number=number,
                            session_id="synthetic-wrist", monotonic_ns=tick, timestamp_ns=stamp)
            for side,serial in DEFAULT_SERIALS.items():
                _publish_frame(dirs[side], dict(metadata, serial=serial, camera_name="wrist_"+side,data=blank))
            points = np.empty((0,3),np.float32)
            store.write(points, color.getvalue(), depth, calibration, width, height,
                        host_monotonic_ns=tick, host_timestamp_ns=stamp)
            gemini.write(points, blank, depth, dict(calibration, source="gemini336",
                         point_cloud_frame="gemini336_color_optical_frame"), width, height,
                         host_monotonic_ns=tick, host_timestamp_ns=stamp)
            time.sleep(1 / 30)
    finally:
        store.close(unlink=True)
        gemini.close(unlink=True)


def check_live_acquisition():
    import fcntl
    from pathlib import Path
    from uuid import uuid4
    from kata.detection import TargetNotDetected
    from kata.perception import Perception

    rid = str(uuid4())
    root = Path("/runs") / rid
    root.mkdir()
    from shutil import copytree
    copytree("/kata/library/profiles", root / "profiles")
    job = dict(run_id=rid, step=1, mode="live", profile="sadocupyakan-v2",
              operation="observe", args={"region":"right"}, inputs={})
    with (root / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        try:
            Perception().handle("skill", job)
        except TargetNotDetected as error:
            assert (error.source, error.attempts) == ("D435", 3)
        else:
            raise AssertionError("Accepted an empty tabletop")
        assert not (root / "io-session").exists()
    print("D435: 3 distinct synthetic empty-table frames, target_not_detected before I/O")


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish_table()
    else:
        check_live_acquisition()
