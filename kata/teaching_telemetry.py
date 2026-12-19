"""Bounded, local handoff from live monitors to the teaching writer."""
import json
import logging
import os
from pathlib import Path
import time

ROOT = Path("/teaching-telemetry")
NAMES = ("status", "scene", "skills", "perception", "cloud", "objects")
DIAG = "/diagnostics"
PREFIX = "/kata/operator/"


def publish(name, value):
    try:
        if time.time() - (ROOT / "active").stat().st_mtime > 3:
            return
        data = value if isinstance(value, bytes) else json.dumps(value, separators=(",", ":")).encode()
        stamp = time.time_ns()
        target = ROOT / f"{stamp}.{name}"
        tmp = ROOT / f".{os.getpid()}.{name}"
        tmp.write_bytes(data)
        tmp.replace(target)
    except FileNotFoundError:
        pass
    except (OSError, TypeError, ValueError):
        logging.exception("Teaching telemetry %s", name)


class RecordedChannel:
    def __init__(self, name, channel):
        self.name, self.channel = name, channel

    def log(self, packet):
        self.channel.log(packet)
        publish(self.name, packet)


def assets(root=Path("/teaching-assets")):
    import base64
    for path in sorted((root / "models").iterdir()):
        if path.suffix in {".glb", ".jpg"}:
            yield path.name, base64.b64encode(path.read_bytes()).decode()
    for filename, name in (("deskAsset.ts", "desk.glb"), ("robotAsset.ts", "robot.json.gz")):
        yield name, (root / "assets" / filename).read_text().split('"', 2)[1]


class Telemetry:
    def __init__(self, capture, codec):
        self.capture = capture
        self.channels = {"diagnostics": capture.writer.add_connection(
            DIAG, "diagnostic_msgs/msg/DiagnosticArray", typestore=codec.typestore)}
        self.codec = codec
        if not ROOT.is_dir():
            self.active = None
            return
        for name in NAMES:
            self.channels[name] = capture.writer.add_connection(
                PREFIX + name, "std_msgs/msg/String", typestore=codec.typestore)
        models = capture.writer.add_connection(PREFIX + "assets", "std_msgs/msg/String", typestore=codec.typestore)
        for name, data in assets():
            capture.append(models, capture.started_ns, codec.serialize_json(dict(name=name, data=data)))
        self.active = ROOT / "active"
        self.active.touch()

    def poll(self):
        if self.active is None:
            return
        self.active.touch()
        for path in sorted(ROOT.iterdir()):
            stamp, _, name = path.name.partition(".")
            if not stamp.isdigit() or name not in self.channels:
                continue
            if int(stamp) >= self.capture.started_ns:
                data = path.read_bytes()
                if name != "diagnostics":
                    msg = self.codec.typestore.types["std_msgs/msg/String"](data.decode())
                    data = self.codec.typestore.serialize_cdr(msg, "std_msgs/msg/String")
                self.capture.append(self.channels[name], int(stamp), data)
            path.unlink()

    def close(self):
        if self.active is None:
            return
        self.poll()
        self.active.unlink(missing_ok=True)
        for name, channel in self.channels.items():
            if not self.capture.counts[channel.topic]:
                logging.warning("No teaching samples for %s", name)
