"""Read the active skill display artifacts against the actual robot I/O clock."""
import json
from pathlib import Path
from uuid import UUID

import numpy as np


class Tail:
    """Leave partial lines at the cursor until the journal writer finishes them."""
    def __init__(self, path):
        self.path = path
        self.offset = 0

    def rows(self):
        if not self.path.is_file():
            return
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                yield json.loads(line)


class RunView:
    def __init__(self, reference, solver, skills, runs=Path("/runs")):
        self.ref, self.solver, self.runs = reference, solver, runs
        self.labels = {name:spec.get("name", name) for name,spec in skills.items()}
        self.dp_skills = {name for name,spec in skills.items() if spec.get("service") == "trajectory/wrist-dp"}
        self.reset(None)

    def reset(self, run_id):
        self.run_id = run_id
        self.directory = self.runs / str(UUID(run_id)) if run_id else None
        self.motion = Tail(self.directory / "robot-io.jsonl") if run_id else None
        self.events = Tail(self.directory / "skill-calls.jsonl") if run_id else None
        self.calls = {}
        self.first_call = self.latest = self.last_segment = None
        self.section_key = self.section = None
        self.reference_frame = 0

    def update(self, run):
        if run.get("run_id") != self.run_id:
            self.reset(run.get("run_id"))
        table, origin = self.ref["anchors"]["table"], "reference"
        completed_frame = 0
        for item in run.get("results", []):
            outputs = item.get("outputs", {})
            if "last_frame" in item:
                completed_frame = item["last_frame"]
            for key in ("initial","verified","handover"):
                if key in outputs and "anchors" in outputs[key]:
                    table, origin = outputs[key]["anchors"]["table"], key
        if self.motion:
            for row in self.motion.rows():
                self.latest = row
                if row.get("segment_id"):
                    self.last_segment = row
        if self.events:
            for event in self.events.rows():
                ident, ns = event["id"], event["monotonic_ns"]
                if self.first_call is None:
                    self.first_call = ns
                if event["event"] == "call":
                    label = self.labels.get(event["skill"],event["skill"])
                    if event.get("task_name"):
                        label = event["task_name"] + " · " + label
                    self.calls[ident] = dict(id=ident, parent=event["parent"], step=event["step"],
                                             skill=event["skill"], name=label, task_name=event.get("task_name"),
                                             module=event["service"], at=round((ns-self.first_call)*1e-9,3),
                                             state="running", outputs=[])
                elif ident in self.calls:
                    self.calls[ident].update(state=event["event"], outputs=event.get("outputs", []),
                                             error=(event.get("error") or {}).get("message"))
        self.reference_frame = max(self.reference_frame, completed_frame)
        plan, prediction = [], None
        if run.get("state") == "running" and run.get("step"):
            directory = self.directory / f"step-{run['step']}"
            plan = self.remaining_section(directory)
            if run.get("skill") in self.dp_skills:
                plan = []
                path = directory / "operator-prediction.json"
                if path.is_file():
                    prediction = json.loads(path.read_bytes())
                    if prediction.get("reference_frame") is not None:
                        self.reference_frame = max(self.reference_frame, prediction["reference_frame"])
        latest = self.latest
        return dict(run_id=self.run_id, frame=self.ref["ee_frame"], step=run.get("step"), reference_frame=self.reference_frame,
                    measured=latest["measured"] if latest else self.ref["commands_rad"][0], table=table,
                    joint_source="feedback" if latest else "reference", table_source=origin,
                    measured_monotonic_ns=latest.get("monotonic_ns") if latest else None,
                    targets=self.ee(latest["command"]) if latest else [], trail=[], plan=plan, prediction=prediction)

    def remaining_section(self, directory):
        path = directory / "operator-section.npz"
        if not path.is_file():
            return []
        key = (path, path.stat().st_mtime_ns)
        if key != self.section_key:
            with np.load(path, allow_pickle=False) as data:
                self.section = (str(data["segment_id"]), data["times"], int(data["first_frame"]),
                                [self.ee(q) for q in data["commands"]])
            self.section_key = key
        segment_id, times, first_frame, poses = self.section
        row = self.last_segment
        started = row is not None and row["segment_id"] == segment_id
        elapsed = row["elapsed"] if started else 0.
        if first_frame >= 0:
            self.reference_frame = first_frame + float(np.interp(elapsed, times, np.arange(len(times))))
        if started and elapsed >= times[-1]:
            return []
        next_index = int(np.searchsorted(times, elapsed, side="right"))
        start = self.ee(row["command"]) if started else poses[0]
        # Include the exact boundary, including when decimation skips the final sample.
        stride = max(1, (len(poses) - next_index) // 160)
        return [start, *poses[next_index:-1:stride], poses[-1]]

    def ee(self, q):
        return self.solver.forward(np.asarray(q))[:, :3, 3].round(5).tolist()
