"""One atomic, timestamped D435 JPEG for the live Zenoh viewer."""
import logging
from pathlib import Path
import struct
import time

from PIL import Image


MAX_WIDTH, MAX_HEIGHT = 640, 360
JPEG_QUALITY = 65
OPTICAL_FRAME = "d435_color_optical_frame"
CAPTURE = struct.Struct("<QQ")  # Host timestamp and monotonic timestamp of the same aligned capture.


def preview_path(ring_name):
    return Path("/dev/shm") / (ring_name + ".zenoh-preview")


class PreviewWriter:
    def __init__(self, path):
        self.path = path
        self.temporary = path.with_suffix(".tmp")
        self.error = None

    def write(self, image, stamp, mono):
        scale = min(1, MAX_WIDTH / image.width, MAX_HEIGHT / image.height)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        try:
            small = image.resize(size, Image.Resampling.BOX, reducing_gap=1.0)
            with self.temporary.open("wb") as stream:
                stream.write(CAPTURE.pack(stamp, mono))
                small.save(stream, format="JPEG", quality=JPEG_QUALITY)
            self.temporary.replace(self.path)
            self.error = None
        except OSError as exc:
            # The RGB-D capture must keep running even if the viewer frame cannot be written.
            if str(exc) != self.error:
                logging.warning("Cannot publish D435 preview: %s", exc)
                self.error = str(exc)


def latest_preview(path, previous, max_age_ms):
    with path.open("rb") as stream:
        header = stream.read(CAPTURE.size)
        if len(header) != CAPTURE.size:
            raise ValueError("Incomplete D435 preview header")
        stamp, mono = CAPTURE.unpack(header)
        if mono <= previous or not 0 <= time.monotonic_ns() - mono <= max_age_ms * 10**6:
            return None
        jpeg = stream.read()
    if not stamp or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        raise ValueError("Invalid D435 preview JPEG or capture timestamp")
    return mono, stamp, jpeg
