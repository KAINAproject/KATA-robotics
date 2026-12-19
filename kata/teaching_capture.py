"""Write timestamped teaching data in Perception, beside the camera ring buffers."""
import base64
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
import time
from uuid import UUID

from rosbags.rosbag2 import Reader, Writer
from rosbags.rosbag2.writer import CompressionFormat, CompressionMode, StoragePlugin

from .teaching_telemetry import Telemetry
from .camera_topics import RGBD, WRISTS
from .modules import profile_path, read, recognition_history, run_dir, write

RECOGNITION = "/kata/recognition"
JOINTS = "/joint_states"
META = "/kaina/camera/frame_metadata"
REQUIRED = {JOINTS, *WRISTS.values(), *RGBD["d435"]}


class Capture:
    def __init__(self, directory, stop):
        self.directory = directory
        self.stop = stop
        self.counts = Counter()
        self.dropped = Counter()
        self.progress_at = 0
        self.started_ns = time.time_ns()
        self.started = time.monotonic()
        self.last_seen = {}
        self.writer = Writer(directory / "teaching", version=9, storage_plugin=StoragePlugin.MCAP)
        self.writer.set_compression(CompressionMode.STORAGE, CompressionFormat.ZSTD)

    def append(self, channel, stamp, data):
        self.writer.write(channel, stamp, data)
        self.counts[channel.topic] += 1
        self.last_seen[channel.topic] = time.monotonic()

    def progress(self, force=False):
        now = time.monotonic()
        if force or now >= self.progress_at:
            write(self.directory / "teaching-progress.json",
                  dict(counts=self.counts, dropped=self.dropped, elapsed_s=round(now-self.started, 2)))
            self.progress_at = now + .3

    def stopping(self):
        if self.stop.is_set():
            raise InterruptedError("録画の所有者が終了しました")
        return (self.directory / "teaching-stop").exists()


def capture_clip(capture, path):
    with Reader(path) as source:
        channels = {c.id:capture.writer.add_connection(c.topic, c.msgtype, msgdef=c.msgdef.data, rihs01=c.digest)
                    for c in source.connections}
        origin = time.monotonic()
        first = None
        for c, stamp, payload in source.messages():
            if first is None:
                first = stamp
            due = origin + (stamp - first) * 1e-9
            while time.monotonic() < due:
                if capture.stopping():
                    return
                capture.stop.wait(min(.03, max(0, due - time.monotonic())))
            if capture.stopping():
                return
            capture.append(channels[c.id], stamp, payload)
            capture.progress()


class RecognitionRecorder:
    """Follow the inference run independently of the teaching session ID."""
    def __init__(self, capture, codec, channel):
        self.capture = capture
        self.codec = codec
        self.channel = channel
        self.seen = set()
        self.observation = None

    def poll(self):
        root = self.capture.directory.parent
        try:
            rid = str(UUID(read(root / "latest.json")["run_id"]))
            directory = root / rid
            for row in recognition_history(directory):
                stamp = row["time_ns"]
                key = (rid, stamp, row.get("target"), row["event"])
                if stamp >= self.capture.started_ns and key not in self.seen:
                    self.capture.append(self.channel, stamp, self.codec.serialize_json(row))
                    self.seen.add(key)
            index = directory / "latest-observation.json"
            version = (rid, index.stat().st_mtime_ns)
            if version == self.observation or version[1] < self.capture.started_ns:
                return
            step = int(read(index)["step"])
            packet = read(directory / f"step-{step}" / "operator-observation.json")
            packet.pop("cloud", None)
            packet.update(run_id=rid, event="observation", step=step)
            self.capture.append(self.channel, version[1], self.codec.serialize_json(packet))
            self.observation = version
        except FileNotFoundError:
            pass  # No inference or observation yet.


def capture_live(capture, job):
    from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
    from policies.common.shared_memory import FrameSequenceUnavailable, SharedMemoryRgbReader
    from .observations import recent_wrist_frames

    cameras = read(profile_path(job))["cameras"]
    timeout = cameras["wait_seconds"]
    codec = Ros2CdrCodec()
    types = {RECOGNITION:"std_msgs/msg/String", JOINTS:"sensor_msgs/msg/JointState", META:"std_msgs/msg/String"}
    for color, depth in RGBD.values():
        types.update({color:"sensor_msgs/msg/CompressedImage", depth:"sensor_msgs/msg/Image"})
    types.update({topic:"sensor_msgs/msg/CompressedImage" for topic in WRISTS.values()})
    channels = {name:capture.writer.add_connection(name, msgtype, typestore=codec.typestore)
                for name,msgtype in types.items()}
    recognition = RecognitionRecorder(capture, codec, channels[RECOGNITION])
    began = time.monotonic_ns()
    heads = {}
    joint_seq = 0
    wrist_after = dict.fromkeys(WRISTS, began)

    def write_frame(name, meta, jpeg, depth=None):
        timestamp = meta["timestamp_ns"]
        session = meta["session_id"]
        sequence = meta.get("sequence", meta.get("frame_number"))
        if not jpeg or meta["monotonic_ns"] < began:
            return
        prev_session, prev = heads.get(name, (None, 0))
        if prev_session == session:
            if sequence <= prev:
                return
            capture.dropped[name] += sequence - prev - 1
        info = {k:v for k,v in meta.items() if k not in {"color", "depth_z16"}}
        frame = info.get("calibration", {}).get("point_cloud_frame") or name + "_optical_frame"
        color = RGBD[name][0] if name in RGBD else WRISTS[name]
        capture.append(channels[color], timestamp, codec.serialize_compressed_image(jpeg, frame_id=frame,
                                                                                   timestamp_ns=timestamp))
        if depth:
            raw = codec.serialize_image(depth, width=meta["width"], height=meta["height"], step=meta["depth_stride"],
                                        frame_id=frame, encoding="16UC1", timestamp_ns=timestamp)
            capture.append(channels[RGBD[name][1]], timestamp, raw)
        capture.append(channels[META], timestamp, codec.serialize_json(dict(info, camera=name, frame_id=frame)))
        heads[name] = session, sequence

    with ExitStack() as stack:
        telemetry = Telemetry(capture, codec)
        stack.callback(telemetry.close)
        job.ask("open-teaching-feedback")
        stack.callback(job.ask, "close-teaching-feedback")
        readers = {name:stack.enter_context(closing(SharedMemoryRgbReader(cameras[name], include_depth=True)))
                   for name in RGBD if name in cameras}
        next_joints = 0
        while not capture.stopping():
            for name, reader in readers.items():
                try:
                    latest = reader.read()
                    if latest is None or latest["monotonic_ns"] < began:
                        continue
                    session, previous = heads.get(name, (None, 0))
                    start = latest["sequence"] if latest["session_id"] != session else max(previous + 1, latest["sequence"] - reader.ring_slots + 1)
                    for seq in range(start, latest["sequence"] + 1):
                        data = latest if seq == latest["sequence"] else reader.read(seq)
                        if data and data["session_id"] == latest["session_id"]:
                            write_frame(name, data, data["color"], data["depth_z16"])
                except FrameSequenceUnavailable:
                    continue
            for side in WRISTS:
                try:
                    for meta, jpeg in reversed(recent_wrist_frames(cameras, side, wrist_after[side], limit=16)):
                        write_frame(side, meta, jpeg)
                        wrist_after[side] = meta["monotonic_ns"] + 1
                except FileNotFoundError:
                    continue
            now = time.monotonic()
            if now >= next_joints:
                for seq, stamp, payload in job.ask("read-teaching-feedback", after=joint_seq)["samples"]:
                    capture.append(channels[JOINTS], int(stamp), base64.b64decode(payload, validate=True))
                    joint_seq = seq
                telemetry.poll()
                recognition.poll()
                next_joints = now + .05
            missing = [topic for topic in REQUIRED if now - capture.last_seen.get(topic, capture.started) > timeout]
            if missing:
                raise RuntimeError("教示データの受信タイムアウト " + ", ".join(sorted(missing)))
            capture.progress()
            capture.stop.wait(.012)
        recognition.poll()


def record(job, stop):
    directory = run_dir(job)
    capture = Capture(directory, stop)
    source = "live"
    try:
        with capture.writer:
            if job["mode"] == "recorded":
                clip = Path("/teaching-clip")
                source = read(clip / "source.json")["source"]
                capture_clip(capture, clip)
            else:
                capture_live(capture, job)
    finally:
        capture.progress(force=True)
    missing = sorted(REQUIRED - capture.counts.keys())
    if missing:
        raise ValueError("保存に必要なデータがありません " + ", ".join(missing))
    path, = (directory / "teaching").glob("*.mcap")
    return dict(file=f"{directory.name}/teaching/{path.name}", bytes=path.stat().st_size, counts=capture.counts,
                dropped=capture.dropped, source=source, elapsed_s=round(time.monotonic()-capture.started, 2))
