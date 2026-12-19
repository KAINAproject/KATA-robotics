"""Receive live camera-ring JPEGs through a separate loopback Zenoh session."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
import time

import cv2
import numpy as np
from PIL import Image
import zenoh
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec

from kata.d435_view import latest_rgbd_slot
from kata.d435_preview import PreviewWriter, latest_preview
from kata.d435_zenoh import serve


def check_preview_freshness():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "preview"
        writer = PreviewWriter(path)
        image = Image.new("RGB", (320, 240), "red")
        stamp, mono = time.time_ns(), time.monotonic_ns()
        writer.write(image, stamp, mono - 500_000_000)
        assert latest_preview(path, 0, 100) is None
        writer.write(image, stamp, mono)
        read_mono, read_stamp, jpeg = latest_preview(path, 0, 100)
        assert (read_stamp, read_mono) == (stamp, mono)
        assert latest_preview(path, read_mono, 100) is None
        assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (240, 320, 3)


def receive_frames(session, camera, codec, count):
    messages = Queue()
    stamps, arrival = [], []
    matched = False
    previews = {}
    with session.declare_subscriber("camera/center/rgb", lambda s: messages.put((time.monotonic(), s.payload.to_bytes()))):
        for _ in range(count):
            received_at, payload = messages.get(timeout=12)
            msg = codec.deserialize_compressed_image(payload)
            assert msg["format"] == "jpeg" and msg["frame_id"] == "d435_color_optical_frame"
            if not matched:
                previews[msg["stamp_ns"]] = msg["data"]
                with latest_rgbd_slot(camera) as slot:
                    preview = previews.get(slot.stamp)
                    source = slot.jpeg() if preview else None
                if source:
                    image = cv2.imdecode(np.frombuffer(preview, np.uint8), cv2.IMREAD_COLOR)
                    original = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
                    assert original.shape == (720, 1280, 3) and image.shape == (360, 640, 3)
                    expected = cv2.resize(original, (640, 360), interpolation=cv2.INTER_AREA)
                    assert np.abs(image.astype(np.int16) - expected).mean() < 12
                    assert len(preview) < len(source)
                    matched = True
            stamps.append(msg["stamp_ns"])
            arrival.append(received_at)
    assert matched, "Expected a scaled Zenoh preview with the original camera capture timestamp"
    assert all(a < b for a, b in zip(stamps, stamps[1:])), "Duplicate or out-of-order image"
    rate = (count-1) / (arrival[-1]-arrival[0])
    print(f"{count} D435 JPEGs received, {image.shape[1]}x{image.shape[0]}, {rate:.1f} Hz")
    return stamps


def main():
    check_preview_freshness()
    profile = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
    endpoint = "udp/127.0.0.1:17448?rel=0"
    profile["zenoh"].update(endpoint=endpoint, connect_timeout_ms=300)
    router = zenoh.Config.from_json5(json.dumps({
        "mode": "router", "listen": {"endpoints": [endpoint]},
        "transport": {"shared_memory": {"enabled": False}},
        "scouting": {"multicast": {"enabled": False}, "gossip": {"enabled": False}},
    }))
    camera = Path("/dev/shm") / profile["cameras"]["d435"]
    codec, stop = Ros2CdrCodec(), Event()
    with ThreadPoolExecutor(max_workers=1) as worker:
        publisher = worker.submit(serve, profile, stop)
        try:
            time.sleep(.6)  # The publisher must also start before the controller.
            with zenoh.open(router) as session:
                before = receive_frames(session, camera, codec, 60)
            with zenoh.open(router) as restarted:
                after = receive_frames(restarted, camera, codec, 30)
            assert before[-1] < after[0]
        finally:
            stop.set()
            publisher.result(timeout=5)


if __name__ == "__main__":
    main()
