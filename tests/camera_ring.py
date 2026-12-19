"""Run the live cup acquisition path against a synthetic table across two containers."""
import sys
import time


def publish_table(*, include_gemini=True):
    from io import BytesIO
    from pathlib import Path
    import json

    import numpy as np
    from PIL import Image
    from d435_preview import PreviewWriter, preview_path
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
    table_image = Image.new("RGB", (width, height), (200, 200, 200))
    table_image.save(color, format="JPEG")
    preview = PreviewWriter(preview_path("kaina_d435_frames"))
    store = SharedMemoryFrameStore("kaina_d435_frames", width * height, create=True, ring_slots=16)
    gemini = (SharedMemoryFrameStore("kaina_gemini336_frames", width * height, create=True, ring_slots=16)
              if include_gemini else None)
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
            preview.write(table_image, stamp, tick)
            metadata = dict(width=width, height=height, rotation_degrees=180, frame_number=number,
                            session_id="synthetic-wrist", monotonic_ns=tick, timestamp_ns=stamp)
            for side,serial in DEFAULT_SERIALS.items():
                _publish_frame(dirs[side], dict(metadata, serial=serial, camera_name="wrist_"+side,
                                                frame_id=f"wrist_{side}_color_optical_frame", data=blank))
            points = np.empty((0,3),np.float32)
            store.write(points, color.getvalue(), depth, calibration, width, height,
                        host_monotonic_ns=tick, host_timestamp_ns=stamp)
            if gemini is not None:
                gemini.write(points, blank, depth, dict(calibration, source="gemini336",
                             point_cloud_frame="gemini336_color_optical_frame"), width, height,
                             host_monotonic_ns=tick, host_timestamp_ns=stamp)
            time.sleep(1 / 30)
    finally:
        store.close(unlink=True)
        if gemini is not None:
            gemini.close(unlink=True)


def serve_test_perception():
    from unittest.mock import patch
    from kata import perception
    from kata.modules import serve

    class SyntheticTable(perception.Perception):
        def scene(self, job, stop):
            if job["profile"] == "test-empty-table":
                with patch.object(perception, "MODE", "live"):
                    return super().scene(job, stop)
            return super().scene(job, stop)

    serve(SyntheticTable())


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish_table(include_gemini="--d435-only" not in sys.argv[2:])
    else:
        serve_test_perception()
