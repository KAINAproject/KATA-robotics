"""Read a camera-owned KAINA v3 XYZ buffer and its matching color image directly."""
import base64
import json
from pathlib import Path
import time
from uuid import UUID

import cv2
import numpy as np
from .d435_view import read_d435
from kaina_policy.integrations.table_geometry import rotation_from_camera


# Table anchor axes are depth, width and height above the centre of the top.
# The 600 × 900 mm desk gets a 50 mm rim and room above it for the utensils.
TABLE_MIN = np.array([-.35, -.50, -.05])
TABLE_MAX = np.array([.35, .50, .35])


def latest_cloud(path, mount, table, previous, request=None):
    table = np.asarray(table, dtype=float)
    if table.shape != (4,4) or not np.isfinite(table).all():
        raise ValueError("机の姿勢を待っています")
    table_key = table.tobytes()
    last_frame = previous[:2] if previous and previous[2] == table_key else None
    identity, data = read_d435(path, last_frame, request)
    key = (*identity, table_key)
    if data is None:
        return key, None
    stamp, _, color, optical = data
    session, sequence = identity
    valid = np.isfinite(optical).all(axis=-1) & (optical[:,:,2] >= .15) & (optical[:,:,2] <= 2.)
    xyz = optical[valid] @ mount[:3,:3].T + mount[:3,3]
    local = (xyz - table[:3,3]) @ table[:3,:3]
    near = np.all((local >= TABLE_MIN) & (local <= TABLE_MAX), axis=1)
    packed = np.rint(xyz[near]*1000).astype("<i2")
    rgb = color[:,:,::-1][valid][near]
    cloud = dict(count=len(packed), xyz_mm_le=base64.b64encode(packed).decode(), rgb=base64.b64encode(rgb).decode())
    return key, dict(session=str(session), sequence=str(sequence), timestamp_ns=str(stamp), table=table.tolist(), cloud=cloud)


def bowl_snapshot(run, runs=Path("/runs")):
    step = run.get("step")
    if run.get("state") != "running" or type(step) is not int or not run.get("run_id"):
        return None
    try:
        path = runs / str(UUID(run["run_id"])) / f"step-{step}" / "operator-bowl-cloud.json"
        packet = json.loads(path.read_bytes())
        if 0 <= time.monotonic_ns() - int(packet["monotonic_ns"]) < 600_000_000:
            return packet
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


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
        if mode == "live" and (snapshot := bowl_snapshot(run)):
            self.next_read = now + .05
            self.key = None
            channel.log(dict(snapshot, run_id=rid, mode=mode, frame=self.frame, source="bowl_dp3"))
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
