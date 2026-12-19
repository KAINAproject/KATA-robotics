"""Forward the latest D435 preview to the controller's ROS 2 Zenoh bridge."""
import json
import logging
from pathlib import Path
import signal
from threading import Event

import zenoh
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec

from .camera_topics import RGB_TOPICS
from .d435_preview import OPTICAL_FRAME, latest_preview, preview_path


def publish_frames(cameras, publisher, codec, stop):
    path = preview_path(cameras["d435"])
    max_age_ms = min(100, cameras["max_age_ms"])
    previous = 0
    last_error = None
    while not stop.is_set():
        try:
            sample = latest_preview(path, previous, max_age_ms)
        except (OSError, ValueError) as exc:
            if str(exc) != last_error:
                logging.warning("Waiting for D435: %s", exc)
                last_error = str(exc)
            stop.wait(.05)
            continue
        if sample is not None:
            mono, stamp, jpeg = sample
            payload = codec.serialize_compressed_image(jpeg, frame_id=OPTICAL_FRAME, timestamp_ns=stamp)
            publisher.put(payload)
            if not previous or last_error is not None:
                logging.info("Publishing D435 preview frames (%s)", OPTICAL_FRAME)
            previous, last_error = mono, None
        stop.wait(.002)


def serve(profile, stop):
    settings = profile["zenoh"]
    key = RGB_TOPICS["d435"].lstrip("/")
    endpoint = settings["endpoint"]
    config = zenoh.Config.from_json5(json.dumps({
        "mode": "client",
        "connect": {"endpoints": [endpoint], "timeout_ms": settings["connect_timeout_ms"], "exit_on_failure": True},
        "transport": {"shared_memory": {"enabled": False}},
        "scouting": {"multicast": {"enabled": False}, "gossip": {"enabled": False}},
    }))
    codec = Ros2CdrCodec()
    logging.info("D435 Zenoh key %s via %s", key, endpoint)
    last_error = None
    while not stop.is_set():
        try:
            with zenoh.open(config) as session, session.declare_publisher(
                key, reliability=zenoh.Reliability.BEST_EFFORT, congestion_control=zenoh.CongestionControl.DROP,
                express=True,
            ) as publisher:
                last_error = None
                publish_frames(profile["cameras"], publisher, codec, stop)
        except zenoh.ZError as exc:
            if str(exc) != last_error:
                logging.warning("Waiting for Zenoh %s: %s", endpoint, exc)
                last_error = str(exc)
            stop.wait(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    profile = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
    serve(profile, stop)
