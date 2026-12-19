"""Run inside the perception image with the live model mounts, without robot access."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from rosbags.rosbag2 import Reader
from kata.teaching_capture import Capture
from kata.teaching_telemetry import DIAG, NAMES, PREFIX, Telemetry, publish


def test_telemetry_roundtrip():
    codec = Ros2CdrCodec()
    store = codec.typestore
    types = store.types
    header = types["std_msgs/msg/Header"](types["builtin_interfaces/msg/Time"](1, 2), "test")
    row = types["diagnostic_msgs/msg/DiagnosticStatus"](2, "wrist", "test fault", "test", [])
    kind = "diagnostic_msgs/msg/DiagnosticArray"
    raw = bytes(store.serialize_cdr(types[kind](header, [row]), kind))
    with TemporaryDirectory() as tmp, patch("kata.teaching_telemetry.ROOT", Path(tmp)):
        capture = Capture(Path(tmp), Event())
        with capture.writer:
            telemetry = Telemetry(capture, codec)
            publish("diagnostics", raw)
            for name in NAMES:
                publish(name, {"label": "茶筅", "topic": name})
            telemetry.poll()
            telemetry.close()
        with Reader(Path(tmp) / "teaching") as bag:
            models = set()
            for channel, _, data in bag.messages():
                msg = store.deserialize_cdr(data, channel.msgtype)
                if channel.topic == DIAG:
                    assert data == raw and msg.status[0].level == 2
                elif channel.topic == PREFIX + "assets":
                    asset = json.loads(msg.data)
                    models.add(asset["name"])
                    if asset["name"].endswith(".glb"):
                        assert base64.b64decode(asset["data"])[:4] == b"glTF"
                else:
                    assert json.loads(msg.data) == {"label": "茶筅", "topic": channel.topic.removeprefix(PREFIX)}
            assert {"desk.glb", "robot.json.gz", "tatami.jpg"} <= models
            assert capture.counts[DIAG] == 1
            assert all(capture.counts[PREFIX + name] == 1 for name in NAMES)


if __name__ == "__main__":
    test_telemetry_roundtrip()
