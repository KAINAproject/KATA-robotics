"""Recorded-mode camera producer. Publish teaching frames in the D435 v3 camera ring."""
from bisect import bisect_left
from io import BytesIO
import json
from pathlib import Path
import signal
from threading import Event
from zipfile import BadZipFile, ZipFile

import numpy as np
from shared_memory import SharedMemoryFrameStore  # The camera image's native writer.

SHM = Path("/dev/shm")
ARCHIVES = Path("/reference/operator-scenes")


class TeachingCamera:
    def __init__(self):
        self.archive = self.store = self.task = self.last = None

    def close(self):
        if self.archive is not None:
            self.archive.close()
        if self.store is not None:
            self.store.close(unlink=True)
        self.archive = self.store = self.task = self.last = None

    def load(self, task):
        self.close()
        if not task or not all(c.isalnum() or c in "-_" for c in task):
            raise ValueError("点群の教示タスクが不明です")
        self.archive = ZipFile(ARCHIVES / (task + ".zip"))
        self.info = json.loads(self.archive.read("index.json"))
        if self.info["task"] != task:
            raise ValueError("点群の教示タスクが一致しません")
        self.rays = np.load(BytesIO(self.archive.read("rays.npy")), allow_pickle=False)
        self.stamps = sorted(int(n[:-5]) for n in self.archive.namelist() if n.endswith(".rgbd"))
        self.height, self.width = self.rays.shape[:2]
        self.store = SharedMemoryFrameStore("kaina_d435_frames", self.width*self.height,
                                            max_color_bytes=128*1024, create=True, ring_slots=16)
        self.task = task

    def publish(self, request):
        if self.task != request["task"]:
            self.load(request["task"])
        tick = self.info["origin_ns"] + round(request["frame"] * 1e9 / self.info["fps"])
        i = bisect_left(self.stamps, tick)
        stamp = min(self.stamps[max(0, i-1):i+1], key=lambda t: abs(t-tick))
        if abs(stamp-tick) > 300_000_000:
            raise ValueError("この教示時刻のD435フレームがありません")
        key = request["run_id"], stamp
        if key == self.last:
            return
        data = self.archive.read(f"{stamp}.rgbd")
        count = self.width*self.height
        depth = np.frombuffer(data, "<u2", count=count).reshape(self.height, self.width)
        calibration = dict(self.info["calibration"], kata_replay=dict(task=self.task, run_id=request["run_id"],
                           origin_ns=str(self.info["origin_ns"]), fps=self.info["fps"]))
        scale = calibration["depth_scale"]
        self.store.write(self.rays * (depth.astype(np.float32)*scale)[:, :, None], data[2*count:], depth,
                         calibration, self.width, self.height, host_timestamp_ns=stamp, depth_scale=scale)
        self.last = key


def main():
    camera, stop = TeachingCamera(), Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_:stop.set())
    request_path, error_path = SHM / "kata-cloud-cursor.json", SHM / "kata-cloud-error.json"
    try:
        while not stop.is_set():
            if request_path.exists():
                request = json.loads(request_path.read_bytes())
                try:
                    camera.publish(request)
                    error_path.unlink(missing_ok=True)
                except (OSError, ValueError, KeyError, BadZipFile) as exc:
                    error = dict(task=request["task"], run_id=request["run_id"], error=str(exc))
                    tmp = error_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(error, ensure_ascii=False))
                    tmp.replace(error_path)
                    stop.wait(.4)
            stop.wait(.02)
    finally:
        camera.close()


if __name__ == "__main__":
    main()
