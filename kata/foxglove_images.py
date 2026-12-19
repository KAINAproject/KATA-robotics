"""Publish camera JPEGs and DP input masks to standard Foxglove Image panels."""
import base64
from bisect import bisect_left
import json
import logging
from pathlib import Path
from threading import Event
import time
from zipfile import BadZipFile, ZipFile
import zlib

import cv2
from foxglove.channels import CompressedImageChannel
from foxglove.messages import CompressedImage, Timestamp
from foxglove.websocket import ServerListener
import numpy as np

from .camera_topics import D435_CUP_MASK_TOPIC, DP_MASK_TOPIC, RGB_TOPICS, WRISTS
from .d435_view import live_rgbd_image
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

    return live_rgbd_image(cameras, camera, previous)


def render_dp_masks(packets):
    height = max((packet["shape"][0] for packet in packets.values()), default=224)
    width = max((packet["shape"][1] for packet in packets.values()), default=392)
    if not 0 < height <= 512 or not 0 < width <= 512:
        raise ValueError("Invalid DP mask image dimensions")
    margin, header, gap = 78, 28, 6
    image = np.full((header+2*height+gap, margin+2*width+gap, 3), 28, np.uint8)
    for row, label in enumerate(("EARLIER", "LATEST")):
        cv2.putText(image, label, (5, header+row*(height+gap)+20),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (225, 225, 225), 1, cv2.LINE_AA)
    for column, side in enumerate(WRISTS):
        x = margin+column*(width+gap)
        packet = packets.get(side)
        title = "NO INPUT" if packet is None else f'{packet["target"]} (step {packet["step"]})'
        cv2.putText(image, f"{side.upper()}  /  {title}", (x+4, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, (225, 225, 225), 1, cv2.LINE_AA)
        if packet is None:
            continue
        h, w = packet["shape"]
        layers = packet["layers"]
        if min(h, w) <= 0 or (h*w) % 8 or layers not in (1, 2) or len(packet["masks"]) != 2:
            raise ValueError("Invalid DP mask history")
        packed_size = layers*h*w//8
        for row, encoded in enumerate(packet["masks"]):
            decoder = zlib.decompressobj()
            packed = decoder.decompress(base64.b64decode(encoded, validate=True), packed_size+1)
            if len(packed) != packed_size or not decoder.eof or decoder.unused_data:
                raise ValueError("Invalid packed DP mask")
            pixels = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(layers, h, w)
            y = header+row*(height+gap)
            tile = image[y:y+h, x:x+w]
            tile[:] = 0
            if layers == 2:
                tile[pixels[1] != 0] = (0, 165, 255)
            tile[pixels[0] != 0] = 255
    ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("Cannot encode DP masks as PNG")
    return png.tobytes()


class OperatorImages(ServerListener):
    def __init__(self, cameras, directory, runs=Path("/runs")):
        self.cameras, self.directory = cameras, directory
        self.runs = runs
        self.channels = {name: CompressedImageChannel(topic) for name, topic in RGB_TOPICS.items()}
        self.dp_masks = CompressedImageChannel(DP_MASK_TOPIC)
        self.cup_mask = CompressedImageChannel(D435_CUP_MASK_TOPIC)
        self.refresh = {topic: Event() for topic in (*RGB_TOPICS.values(), DP_MASK_TOPIC, D435_CUP_MASK_TOPIC)}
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

    def poll_dp_masks(self, run_id):
        if not self.dp_masks.has_sinks():
            return
        try:
            sources = {}
            if run_id:
                for side in WRISTS:
                    path = self.runs / run_id / f"operator-dp-masks-{side}.json"
                    try:
                        sources[side] = path, path.stat().st_mtime_ns
                    except FileNotFoundError:
                        pass
            key = tuple((side, version) for side, (_, version) in sources.items())
            refresh = self.refresh[DP_MASK_TOPIC]
            if self.last.get("dp_masks") == key and not refresh.is_set():
                return
            packets = {side: json.loads(path.read_bytes()) for side, (path, _) in sources.items()}
            sec, nsec = divmod(max((p["timestamp_ns"] for p in packets.values()), default=time.time_ns()), 10**9)
            self.dp_masks.log(CompressedImage(timestamp=Timestamp(sec=sec, nsec=nsec),
                                              frame_id="kata_wrist_dp_masks", format="png", data=render_dp_masks(packets)))
            refresh.clear()
            self.last["dp_masks"] = key
            self.errors.pop("dp_masks", None)
        except (OSError, ValueError, KeyError, TypeError, cv2.error, zlib.error) as exc:
            if self.errors.get("dp_masks") != str(exc):
                logging.warning("Foxglove DP masks: %s", exc)
                self.errors["dp_masks"] = str(exc)

    def poll_cup_mask(self, run_id):
        if not run_id or not self.cup_mask.has_sinks():
            return
        refresh = self.refresh[D435_CUP_MASK_TOPIC]
        path = self.runs / run_id / "operator-d435-cup-mask.json"
        try:
            version = path.stat().st_mtime_ns
            if self.last.get("cup_mask") == version and not refresh.is_set():
                return
            packet = json.loads(path.read_bytes())
            sec, nsec = divmod(int(packet["timestamp_ns"]), 10**9)
            self.cup_mask.log(CompressedImage(timestamp=Timestamp(sec=sec, nsec=nsec), frame_id=packet["frame_id"],
                                              format="png", data=base64.b64decode(packet["png"], validate=True)))
            refresh.clear()
            self.last["cup_mask"] = version
            self.errors.pop("cup_mask", None)
        except FileNotFoundError:
            return
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
            if self.errors.get("cup_mask") != str(exc):
                logging.warning("Foxglove D435 cup mask: %s", exc)
                self.errors["cup_mask"] = str(exc)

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
        self.poll_dp_masks(run_id)
        self.poll_cup_mask(run_id)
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
