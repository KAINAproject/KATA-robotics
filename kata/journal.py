"""Move serialization, FK for telemetry and filesystem writes off the command thread."""
import json
from queue import Full, Queue
from threading import Thread
import time


class CommandJournal:
    def __init__(self, path, solver=None, frame=None):
        self.file = path.open("x", buffering=1)
        self.solver = solver
        self.frame = frame
        self.queue = Queue(maxsize=250)
        self.error = None
        self.worker = Thread(target=self._write, name="kata-command-log")
        self.worker.start()

    def record(self, phase, target, measured, *, segment_id=None, elapsed=None, measured_ns=None, nominal=None):
        if self.error is not None:
            raise RuntimeError("Command log failed") from self.error
        try:
            self.queue.put_nowait((time.monotonic_ns(), phase, target.copy(), measured.copy(), segment_id, elapsed, measured_ns,
                                   None if nominal is None else nominal.copy()))
        except Full as exc:
            raise RuntimeError("Command log writer fell behind 250 samples") from exc

    def _write(self):
        try:
            with self.file:
                while (sample := self.queue.get()) is not None:
                    stamp, phase, target, measured, segment_id, elapsed, measured_ns, nominal = sample
                    row = dict(monotonic_ns=str(stamp), phase=phase, command=target.tolist(),
                               measured=measured.tolist())
                    if nominal is not None:
                        row["nominal"] = nominal.tolist()
                    if measured_ns is not None:
                        row["measured_ns"] = str(measured_ns)
                    if segment_id is not None:
                        row.update(segment_id=segment_id, elapsed=elapsed)
                    if self.solver is not None:
                        label = "table" if self.frame == "table_center_900x600_v1" else "root"
                        row["ee_frame"] = self.frame
                        row[f"commanded_ee_{label}_m"] = self.solver.forward(target)[:, :3, 3].tolist()
                        row[f"measured_ee_{label}_m"] = self.solver.forward(measured)[:, :3, 3].tolist()
                    self.file.write(json.dumps(row, allow_nan=False) + "\n")
        except Exception as exc:
            self.error = exc

    def close(self):
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except Full:
                continue
        self.worker.join()
        if self.error is not None:
            raise RuntimeError("Command log failed") from self.error
