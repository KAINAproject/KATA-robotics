"""Serial-bound wrist MJPEG capture shared by Runtime and the camera viewer.

Only the process holding owner.lock opens USB. Other consumers read a bounded
ring of atomic snapshots in /dev/shm. Frames are oriented once before sharing.
"""
from __future__ import annotations

from collections import deque
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import uuid
from typing import Any

LOG = logging.getLogger(__name__)
DEFAULT_SERIALS = {"right": "200901010000", "left": "200901010001"}
DEFAULT_SETTINGS = {"enabled": True, "width": 1280, "height": 720, "fps": 30, "buffer_count": 4, "rotation_degrees": 180,
                    **{side + "_serial": serial for side, serial in DEFAULT_SERIALS.items()}}
RING_SLOTS = 64


class FrameRate:
    """Measure arrivals over the last two seconds, independent of requested FPS."""
    def __init__(self) -> None:
        self.samples: deque[int] = deque()

    def update(self, stamp_ns: int) -> float | None:
        self.samples.append(stamp_ns)
        while len(self.samples) > 2 and self.samples[0] < stamp_ns - 2_000_000_000:
            self.samples.popleft()
        if len(self.samples) < 2 or stamp_ns <= self.samples[0]:
            return None
        return round((len(self.samples) - 1) * 1e9 / (stamp_ns - self.samples[0]), 1)


def wrist_side(serial: str, settings: dict[str, Any] | None = None) -> str | None:
    settings = settings or DEFAULT_SETTINGS
    return next((side for side in DEFAULT_SERIALS if settings.get(side + "_serial") == serial), None)


def camera_path(serial: str, directory: Path = Path("/dev/v4l/by-id")) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", serial):
        raise ValueError("invalid wrist camera serial")
    paths = list(directory.glob(f"usb-*_{serial}-video-index0"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one wrist camera with serial {serial}; found {len(paths)}")
    return str(paths[0])


def orient_jpeg(data: bytes, rotation_degrees: int = 180) -> bytes:
    """Rotate camera pixels once so every consumer receives the same orientation."""
    if rotation_degrees == 0:
        return data
    if rotation_degrees != 180:
        raise ValueError("wrist rotation must be 0 or 180 degrees")
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Cannot decode wrist camera JPEG for rotation")
    image = cv2.rotate(image, cv2.ROTATE_180)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("Cannot encode rotated wrist camera JPEG")
    return encoded.tobytes()


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _publish_frame(directory: Path, frame: dict[str, Any]) -> None:
    metadata = {k: v for k, v in frame.items() if k != "data"}
    header = json.dumps(metadata).encode()
    slot = directory / f"{frame['frame_number'] % RING_SLOTS:02d}.frame"
    _atomic_write(slot, header + b"\n" + frame["data"])
    _atomic_write(directory / "latest.json", header)


def _shared_frames(directory: Path, stop: threading.Event, settings: dict[str, Any], reader: dict):
    session = reader.get("session")
    previous = reader.get("previous", 0)
    dropped = reader.get("dropped", 0)
    # Recheck USB ownership after one second, allowing takeover on producer exit.
    deadline = time.monotonic() + 1
    while not stop.is_set() and time.monotonic() < deadline:
        head = json.loads((directory / "latest.json").read_bytes())
        if time.monotonic_ns() - head["monotonic_ns"] > 2_000_000_000:
            raise RuntimeError("Wrist camera producer stopped")
        if any(head.get(key, 0) != settings[key] for key in ("width", "height", "fps", "buffer_count", "rotation_degrees")):
            raise RuntimeError("Wrist capture settings differ; restart the camera viewer after changing settings")
        if session != head["session_id"]:
            session = head["session_id"]
            previous = head["frame_number"] - 1
        first = max(previous + 1, head["frame_number"] - RING_SLOTS + 1)
        dropped += max(0, first - previous - 1)
        for number in range(first, head["frame_number"] + 1):
            if stop.is_set():
                return
            header, jpeg = (directory / f"{number % RING_SLOTS:02d}.frame").read_bytes().split(b"\n", 1)
            frame = json.loads(header)
            if frame["session_id"] != session or frame["frame_number"] != number:
                break  # Writer wrapped; retry from the new head on the next poll.
            previous = number
            reader.update(session=session, previous=previous, dropped=dropped)
            yield dict(frame, data=jpeg, shared_ring_dropped_frames=dropped)
        stop.wait(1 / (settings["fps"] * 4))


def frames(side: str, serial: str, stop: threading.Event, *, settings: dict[str, Any] | None = None,
           on_error=None, cache_root: Path = Path("/dev/shm")):
    """Yield timestamped RGB-only frames, retrying unplugged/busy cameras."""
    config = {**DEFAULT_SETTINGS, **(settings or {})}
    if side not in DEFAULT_SERIALS or not re.fullmatch(r"[A-Za-z0-9_-]+", serial):
        raise ValueError("invalid wrist camera identity")
    directory = cache_root / f"kaina-wrist-{serial}"
    directory.mkdir(exist_ok=True)
    import cv2
    reader: dict[str, Any] = {}
    while not stop.is_set():
        try:
            if config.get("source") == "shared_memory":
                yield from _shared_frames(directory, stop, config, reader)
                continue
            with (directory / "owner.lock").open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    yield from _shared_frames(directory, stop, config, reader)
                    continue
                cap = cv2.VideoCapture(camera_path(serial), cv2.CAP_V4L2)
                try:
                    if not cap.isOpened():
                        raise RuntimeError(f"Cannot open {side} wrist camera {serial}")
                    # One V4L2 buffer halved throughput on these cameras. Four
                    # buffers sustain 30 Hz, including the orientation transform.
                    for prop, value in (
                        (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
                        (cv2.CAP_PROP_FRAME_WIDTH, config["width"]),
                        (cv2.CAP_PROP_FRAME_HEIGHT, config["height"]),
                        (cv2.CAP_PROP_FPS, config["fps"]),
                        (cv2.CAP_PROP_BUFFERSIZE, config["buffer_count"]),
                        (cv2.CAP_PROP_CONVERT_RGB, 0),
                    ):
                        if not cap.set(prop, value):
                            raise RuntimeError(f"Camera rejected property {prop}={value}")
                    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = float(cap.get(cv2.CAP_PROP_FPS))
                    if (width, height) != (config["width"], config["height"]) or abs(fps - config["fps"]) > 0.1:
                        raise RuntimeError(f"Camera negotiated {width}x{height}@{fps}, expected {config['width']}x{config['height']}@{config['fps']}")
                    for _ in range(config["buffer_count"] + 2):
                        if stop.is_set():
                            return
                        if not cap.grab():
                            raise RuntimeError("Camera warmup failed")
                    session, number, rate = uuid.uuid4().hex, 0, FrameRate()
                    while not stop.is_set():
                        ok, raw = cap.read()
                        stamp, monotonic = time.time_ns(), time.monotonic_ns()
                        if not ok:
                            raise RuntimeError(f"Cannot read {side} wrist camera {serial}")
                        jpeg = raw.tobytes()
                        if not jpeg.startswith(b"\xff\xd8"):
                            raise RuntimeError("Camera did not return a JPEG payload")
                        jpeg = orient_jpeg(jpeg, config["rotation_degrees"])
                        number += 1
                        frame = dict(camera_name=f"wrist_{side}", serial=serial,
                                     frame_id=f"wrist_{side}_color_optical_frame", format="jpeg",
                                     timestamp_ns=stamp, monotonic_ns=monotonic,
                                     sequence=number, frame_number=number, session_id=session,
                                     width=width, height=height, fps=config["fps"],
                                     buffer_count=config["buffer_count"], rotation_degrees=config["rotation_degrees"],
                                     measured_fps=rate.update(monotonic),
                                     shared_ring_dropped_frames=0, data=jpeg)
                        _publish_frame(directory, frame)
                        yield frame
                finally:
                    cap.release()
        except Exception as exc:
            if on_error:
                on_error(str(exc))
            else:
                LOG.warning("%s wrist camera: %s", side, exc)
            stop.wait(1)


if __name__ == "__main__":
    import argparse
    import signal

    parser = argparse.ArgumentParser(description="Publish one serial-bound wrist camera to its shared frame ring")
    parser.add_argument("side", choices=DEFAULT_SERIALS)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    wrist = {**DEFAULT_SETTINGS, **json.loads(args.config.read_text())["environment"]["wrist_cameras"], "source": "usb"}
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    for _ in frames(args.side, wrist[args.side + "_serial"], stopped, settings=wrist):
        pass
