"""Read committed RGB-D camera slots through a read-only shared-memory mount."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import mmap
import time

import cv2
import numpy as np
from policies.common.shared_memory import GLOBAL_HEADER, SLOT_HEADER, MAGIC, VERSION


@dataclass
class CameraSlot:
    buffer: mmap.mmap
    key: tuple
    stamp: int
    mono: int
    width: int
    height: int
    point_count: int
    xyz_offset: int
    jpeg_offset: int
    jpeg_size: int
    calibration: dict

    def jpeg(self):
        return self.buffer[self.jpeg_offset:self.jpeg_offset + self.jpeg_size]


@contextmanager
def latest_rgbd_slot(path, *, nonblocking=False):
    # SharedMemory opens O_RDWR. mmap with ACCESS_READ also works on live :ro mounts.
    with path.open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH | (fcntl.LOCK_NB if nonblocking else 0))
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            if len(buf) < GLOBAL_HEADER.size:
                raise ValueError("RGB-D共有メモリのヘッダーを待っています")
            magic, ver, slots, header, slot_bytes, max_xyz, max_rgb, max_depth, max_cal, session = GLOBAL_HEADER.unpack_from(buf)
            if (magic != MAGIC or ver != VERSION or header != SLOT_HEADER.size or slots < 1
                    or slot_bytes < header + max_xyz*12 + max_rgb + max_depth + max_cal
                    or GLOBAL_HEADER.size + slots*slot_bytes > len(buf)):
                raise ValueError("RGB-D共有メモリの形式が一致しません")
            latest = None
            for i in range(slots):
                offset = GLOBAL_HEADER.size + i*slot_bytes
                row = SLOT_HEADER.unpack_from(buf, offset)
                if row[1] and row[0] == 2*row[1] and (latest is None or row[1] > latest[0][1]):
                    latest = row, offset + header
            if latest is None:
                raise ValueError("RGB-Dカメラの最初のフレームを待っています")
            row, offset = latest
            sequence, stamp, mono = row[1:4]
            count, jpeg_size, depth_size, cal_size, width, height = row[6:12]
            if (not width or not height or count > max_xyz or not 0 < jpeg_size <= max_rgb
                    or depth_size > max_depth or not 0 < cal_size <= max_cal):
                raise ValueError("RGB-Dカメラのフレームサイズが一致しません")
            rgb_offset = offset + 12*max_xyz
            cal_offset = rgb_offset + max_rgb + max_depth
            calibration = json.loads(buf[cal_offset:cal_offset + cal_size])
            if not isinstance(calibration, dict):
                raise ValueError("RGB-Dカメラの校正形式が一致しません")
            yield CameraSlot(buf, (session, sequence), stamp, mono, width, height, count, offset,
                             rgb_offset, jpeg_size, calibration)


def read_d435(path, previous=None, request=None):
    with latest_rgbd_slot(path) as slot:
        if slot.point_count != slot.width * slot.height:
            raise ValueError("D435のXYZ点群とカラー画像のサイズが一致しません")
        replay = slot.calibration.get("kata_replay")
        if request is not None:
            if not replay or any(replay[k] != request[k] for k in ("task", "run_id")):
                raise ValueError("教示の点群を待っています")
            desired = int(replay["origin_ns"]) + round(request["frame"] * 1e9 / replay["fps"])
            if abs(slot.stamp - desired) > 350_000_000:
                raise ValueError("教示時刻に対応する点群を待っています")
        elif replay or not 0 <= time.monotonic_ns() - slot.mono <= 400_000_000:
            raise ValueError("D435の新しい撮影フレームを待っています")
        if slot.calibration.get("point_cloud_frame", "d435_color_optical_frame") != "d435_color_optical_frame":
            raise ValueError("D435点群の光学座標系が一致しません")
        if slot.key == previous:
            return slot.key, None
        stride = max(1, slot.width // 160)
        optical = np.ndarray((slot.height, slot.width, 3), "<f4", slot.buffer, slot.xyz_offset)[::stride, ::stride].copy()
        jpeg = slot.jpeg()
    color = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if color is None or color.shape[:2] != (slot.height, slot.width):
        raise ValueError("D435点群に対応するカラー画像を取得できません")
    return slot.key, (slot.stamp, slot.mono, color[::stride, ::stride], optical)
