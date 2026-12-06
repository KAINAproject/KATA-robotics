"""Publish the cameras' original JPEGs to standard Foxglove Image panels."""
from bisect import bisect_left
import json
import logging
from pathlib import Path
from threading import Event
import time
from zipfile import BadZipFile, ZipFile

from foxglove.channels import CompressedImageChannel
from foxglove.messages import CompressedImage, Timestamp
from foxglove.websocket import ServerListener

from .camera_topics import RGB_TOPICS, WRISTS
from .d435_view import latest_rgbd_slot
from .observations import recent_wrist_frames


class RecordedImages:
    def __init__(self, directory, task):
        if not task or not all(c.isalnum() or c in "-_" for c in task):
            raise ValueError("Invalid camera recording name")
        self.archive = ZipFile(directory / (task + ".zip"))
        try:
            info = json.loads(self.archive.read("index.json"))
            if info["task"] != task:
                raise ValueError("Camera archive and selected task differ")
            self.origin, self.fps = int(info["origin_ns"]), info["fps"]
            self.sources = info.get("images")
            self.legacy_offset = None
            if self.sources is None:
                # Older operator archives contain only color-aligned D435 RGB-D frames.
                intr = info["calibration"]["color_intrinsics"]
                self.legacy_offset = 2 * intr["width"] * intr["height"]
                stamps = sorted(int(n[:-5]) for n in self.archive.namelist() if n.endswith(".rgbd"))
                self.sources = {"d435": dict(frame_id="d435_color_optical_frame", stamps=stamps)}
        except Exception:
            self.archive.close()
            raise

    def read(self, camera, frame, previous):
        source = self.sources.get(camera)
        if not source or not source["stamps"]:
            return None
        tick = self.origin + round(frame * 1e9 / self.fps)
        stamps = source["stamps"]
        i = bisect_left(stamps, tick)
        stamp = min(stamps[max(0, i-1):i+1], key=lambda ns: abs(ns-tick))
        if stamp == previous or abs(stamp - tick) > 200_000_000:
            return None
        if self.legacy_offset is None:
            data = self.archive.read(f"images/{camera}/{stamp}.jpg")
        else:
            data = self.archive.read(f"{stamp}.rgbd")[self.legacy_offset:]
        return stamp, stamp, source["frame_id"], data


def live_image(cameras, camera, previous):
    if camera in WRISTS:
        recent = recent_wrist_frames(cameras, camera, 0, limit=1)
        if not recent:
            return None
        frame, data = recent[0]
        key = frame["session_id"], frame["frame_number"]
        if key != previous:
            return key, frame["timestamp_ns"], frame["frame_id"], data
        return None

    with latest_rgbd_slot(Path("/dev/shm") / cameras[camera], nonblocking=True) as slot:
        if (slot.key == previous or slot.calibration.get("kata_replay")
                or not 0 <= time.monotonic_ns() - slot.mono <= cameras["max_age_ms"] * 10**6):
            return None
        expected_frame = camera + "_color_optical_frame"
        frame_id = slot.calibration.get("point_cloud_frame", expected_frame)
        if frame_id != expected_frame:
            raise ValueError(f"Unexpected {camera} optical frame {frame_id}")
        return slot.key, slot.stamp, frame_id, slot.jpeg()


class OperatorImages(ServerListener):
    def __init__(self, cameras, directory):
        self.cameras, self.directory = cameras, directory
        self.channels = {name: CompressedImageChannel(topic) for name, topic in RGB_TOPICS.items()}
        self.refresh = {topic: Event() for topic in RGB_TOPICS.values()}
        self.cursor = self.source = self.recording = None
        self.last = {}
        self.errors = {}

    def on_subscribe(self, client, channel):
        refresh = self.refresh.get(channel.topic)
        if refresh is not None:
            # A newly opened panel also gets the current frame while replay is paused.
            refresh.set()

    def update(self, mode, run, frame):
        self.cursor = (mode, run.get("task") or "sadocupyakan-v2", run.get("run_id"), frame)

    def close_recording(self):
        if self.recording is not None:
            self.recording.archive.close()
            self.recording = None

    def poll(self):
        cursor = self.cursor
        if cursor is None:
            return
        mode, task, run_id, frame = cursor
        if self.source != (mode, task, run_id):
            self.close_recording()
            self.source = (mode, task, run_id)
            self.last.clear()
            self.errors.clear()
        for camera, channel in self.channels.items():
            if not channel.has_sinks():
                continue
            refresh = self.refresh[RGB_TOPICS[camera]]
            if refresh.is_set():
                refresh.clear()
                self.last.pop(camera, None)
            try:
                if mode == "recorded":
                    if self.recording is None:
                        self.recording = RecordedImages(self.directory, task)
                    sample = self.recording.read(camera, frame, self.last.get(camera))
                elif mode == "live":
                    sample = live_image(self.cameras, camera, self.last.get(camera))
                else:
                    continue
                if sample is None:
                    continue
                key, stamp, frame_id, data = sample
                if stamp <= 0 or not frame_id or not data.startswith(b"\xff\xd8"):
                    raise ValueError("Missing JPEG, capture timestamp or optical frame")
                sec, nsec = divmod(stamp, 10**9)
                channel.log(CompressedImage(timestamp=Timestamp(sec=sec, nsec=nsec),
                                            frame_id=frame_id, format="jpeg", data=data))
                self.last[camera] = key
                self.errors.pop(camera, None)
            except BlockingIOError:
                continue  # The RGB-D producer is committing its next slot.
            except (OSError, ValueError, KeyError, BadZipFile, TypeError, OverflowError) as exc:
                if self.errors.get(camera) != str(exc):
                    logging.warning("Foxglove camera %s: %s", camera, exc)
                    self.errors[camera] = str(exc)

    def run(self, stop):
        try:
            while not stop.is_set():
                tick = time.monotonic()
                self.poll()
                stop.wait(max(0., tick + .1 - time.monotonic()))
        finally:
            self.close_recording()
