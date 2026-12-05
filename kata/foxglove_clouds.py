"""Read a camera-owned KAINA v3 XYZ buffer and its matching color image directly."""
import base64
import fcntl
import json
import mmap
from pathlib import Path
import time

import cv2
import numpy as np
from policies.common.shared_memory import GLOBAL_HEADER, SLOT_HEADER, MAGIC, VERSION
from kaina_policy.integrations.table_geometry import rotation_from_camera


# Table anchor axes are depth, width and height above the centre of the top.
# The 600 × 900 mm desk gets a 50 mm rim and room above it for the utensils.
TABLE_MIN = np.array([-.35, -.50, -.05])
TABLE_MAX = np.array([.35, .50, .35])


def latest_cloud(path, mount, table, previous, request=None):
    table = np.asarray(table, dtype=float)
    if table.shape != (4,4) or not np.isfinite(table).all():
        raise ValueError("机の姿勢を待っています")
    # multiprocessing.SharedMemory opens O_RDWR even for readers. ACCESS_READ also
    # works on the physical publisher's read-only Docker mount and cannot unlink it.
    with path.open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            if len(buf) < GLOBAL_HEADER.size:
                raise ValueError("D435共有メモリのヘッダーを待っています")
            magic, ver, slots, header, slot_bytes, max_xyz, max_rgb, max_depth, max_cal, session = GLOBAL_HEADER.unpack_from(buf)
            if (magic != MAGIC or ver != VERSION or header != SLOT_HEADER.size or slots < 1
                    or slot_bytes < header + max_xyz*12 + max_rgb + max_depth + max_cal
                    or GLOBAL_HEADER.size + slots*slot_bytes > len(buf)):
                raise ValueError("D435共有メモリの形式が一致しません")
            latest = None
            for i in range(slots):
                offset = GLOBAL_HEADER.size + i*slot_bytes
                row = SLOT_HEADER.unpack_from(buf, offset)
                if row[1] and row[0] == 2*row[1] and (latest is None or row[1] > latest[0][1]):
                    latest = row, offset + header
            if latest is None:
                raise ValueError("D435の最初のフレームを待っています")
            row, offset = latest
            sequence, stamp, mono = row[1:4]
            count, jpeg_size, _, cal_size, width, height = row[6:12]
            if (count != width*height or not count or count > max_xyz or not 0 < jpeg_size <= max_rgb
                    or not 0 < cal_size <= max_cal):
                raise ValueError("D435のXYZ点群とカラー画像のサイズが一致しません")
            rgb_offset = offset+12*max_xyz
            cal_offset = rgb_offset+max_rgb+max_depth
            calibration = json.loads(buf[cal_offset:cal_offset+cal_size])
            replay = calibration.get("kata_replay")
            if request is not None:
                if not replay or any(replay[k] != request[k] for k in ("task","run_id")):
                    raise ValueError("教示の点群を待っています")
                desired = int(replay["origin_ns"]) + round(request["frame"] * 1e9 / replay["fps"])
                if abs(stamp-desired) > 350_000_000:
                    raise ValueError("教示時刻に対応する点群を待っています")
            elif replay or not 0 <= time.monotonic_ns()-mono <= 400_000_000:
                raise ValueError("D435の新しい撮影フレームを待っています")
            if calibration.get("point_cloud_frame", "d435_color_optical_frame") != "d435_color_optical_frame":
                raise ValueError("D435点群の光学座標系が一致しません")
            key = session, sequence, table.tobytes()
            if key == previous:
                return key, None
            stride = max(1, width//160)
            optical = np.ndarray((height,width,3), "<f4", buf, offset)[::stride,::stride].copy()
            jpeg = buf[rgb_offset:rgb_offset+jpeg_size]
    color = cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
    if color is None or color.shape[:2] != (height,width):
        raise ValueError("D435点群に対応するカラー画像を取得できません")
    valid = np.isfinite(optical).all(axis=-1) & (optical[:,:,2] >= .15) & (optical[:,:,2] <= 2.)
    xyz = optical[valid] @ mount[:3,:3].T + mount[:3,3]
    local = (xyz - table[:3,3]) @ table[:3,:3]
    near = np.all((local >= TABLE_MIN) & (local <= TABLE_MAX), axis=1)
    packed = np.rint(xyz[near]*1000).astype("<i2")
    rgb = color[::stride,::stride,::-1][valid][near]
    cloud = dict(count=len(packed), xyz_mm_le=base64.b64encode(packed).decode(), rgb=base64.b64encode(rgb).decode())
    return key, dict(session=str(session), sequence=str(sequence), timestamp_ns=str(stamp), table=table.tolist(), cloud=cloud)


class OperatorClouds:
    def __init__(self, prior, frame, shm=Path("/dev/shm")):
        if prior["coordinate_frame"] != frame:
            raise ValueError("D435 mount and robot frames differ")
        self.mount = np.eye(4)
        self.mount[:3,:3] = rotation_from_camera(prior["camera"])
        self.mount[:3,3] = prior["camera"]["position"]
        self.frame, self.shm = frame, shm
        self.key = self.request = self.error = self.run = None
        self.next_read = self.next_send = 0.
        self.packet = {}

    def poll(self, channel, run, mode, frame, table):
        now = time.monotonic()
        rid = run.get("run_id")
        identity = (mode, rid)
        if identity != self.run:
            self.run, self.key, self.next_read, self.next_send = identity, None, 0., 0.
        if now < self.next_read:
            return
        self.next_read = now + .18
        request = None
        try:
            if mode == "recorded":
                request = dict(run_id=rid, task=run.get("task") or "sadocupyakan-v2", frame=frame)
                if request != self.request:
                    cursor = self.shm / "kata-cloud-cursor.json"
                    tmp = cursor.with_suffix(".tmp")
                    tmp.write_text(json.dumps(request))
                    tmp.replace(cursor)
                    self.request = request
                error = self.shm / "kata-cloud-error.json"
                if error.is_file():
                    last = json.loads(error.read_bytes())
                    if last["task"] == request["task"] and last["run_id"] == rid:
                        raise ValueError(last["error"])
            key, packet = latest_cloud(self.shm / "kaina_d435_frames", self.mount, table, self.key, request)
            if packet:
                self.packet = dict(packet, run_id=rid, mode=mode, frame=self.frame, source="d435_shared_memory")
                self.next_send = 0.
            self.key, self.error = key, None
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            message = "D435の共有メモリを待っています" if isinstance(exc, FileNotFoundError) else str(exc)
            if message != self.error or self.key is not None or self.next_send == 0.:
                self.next_send = 0.
                self.packet = dict(run_id=rid, mode=mode, error=message)
            self.key, self.error = None, message
        if now >= self.next_send:
            channel.log(self.packet)
            self.next_send = now + 1.25
