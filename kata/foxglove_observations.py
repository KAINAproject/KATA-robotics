"""Serve the latest time-stamped recognition, including older recorded runs."""
import json
from pathlib import Path
import time
from uuid import UUID


class OperatorObservations:
    def __init__(self, runs, reference):
        self.runs = runs
        self.reference = reference
        self.key = None
        self.packet = {}
        self.next_send = 0

    def source(self, run, mode):
        rid = run.get("run_id")
        if rid:
            directory = self.runs / str(UUID(rid))
            index = directory / "latest-observation.json"
            if index.is_file():
                current = json.loads(index.read_bytes())
                step = current["step"]
                if type(step) is not int or step < 1:
                    raise ValueError("Invalid observation step")
                path = directory / f"step-{step}" / "operator-observation.json"
                return path, None
        # Recorded runs written before operator snapshots still have the source frame timestamp.
        if mode == "recorded" and run.get("state") not in {"error","interrupted","stopped"}:
            for result in reversed(run.get("results", [])):
                for phase in ("handover","verified","initial"):
                    observed = result.get("outputs", {}).get(phase)
                    if observed and observed.get("quality", {}).get("source") == "bundled_smoke_anchors":
                        path = self.reference / ("handover.json" if phase=="handover" else "initial.json")
                        return path, (phase,str(observed["frame"]["timestamp_ns"]))
            if run.get("task") in {None, "sadocupyakan-v2"}:
                return self.reference / "initial.json", ("reference",None)
        return None, None

    def poll(self, channel, run, mode):
        rid = run.get("run_id")
        try:
            path, legacy = self.source(run, mode)
            key = (rid, path, path.stat().st_mtime_ns if path else None, legacy, mode)
            if key != self.key:
                packet = json.loads(path.read_bytes()) if path else {"phase":"pending","objects":[]}
                packet.pop("cloud", None)
                if legacy:
                    phase, stamp = legacy
                    if stamp is not None and packet["timestamp_ns"] != stamp:
                        raise ValueError("参照点群と観測の時刻が一致しません")
                    packet["phase"] = phase
                self.packet = dict(packet, run_id=rid, mode=mode)
                self.key = key
                self.next_send = 0
        except (OSError, ValueError, KeyError) as exc:
            key = (rid,str(exc))
            if key != self.key:
                self.key = key
                self.packet = dict(run_id=rid, mode=mode, phase="pending", error=str(exc), objects=[])
                self.next_send = 0
        now = time.monotonic()
        if now >= self.next_send:
            channel.log(self.packet)
            self.next_send = now + 1.25
