"""Read the active skill display artifacts against the actual robot I/O clock."""
import json
from pathlib import Path
from uuid import UUID

import numpy as np
from .skill_trace import BACKGROUND_CALLS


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


GRASP_TARGETS = ("bowl", "kettle", "chakin", "chasen", "caddy", "kensui")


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
        self.background_events = Tail(self.runs / BACKGROUND_CALLS)
        self.convergence = Tail(self.directory / "operator-convergence.jsonl") if run_id else None
        self.convergence_by_step = {}
        self.calls = {}
        self.first_call = self.latest = self.last_segment = None
        self.section_key = self.section = None
        self.ik_log = self.ik_endpoint = None
        self.reference_frame = 0
        self.grasp_shots = {}
        self.shot_files = {}

    def remember_shot(self, name, shot):
        previous = self.grasp_shots.get(name)
        if shot and "monotonic_ns" in shot and (not previous or int(shot["monotonic_ns"]) > int(previous["monotonic_ns"])):
            self.grasp_shots[name] = shot

    def read_grasps(self):
        for name in GRASP_TARGETS:
            path = self.directory / f"operator-{name}-grasp.json"
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if self.shot_files.get(name) != version:
                self.remember_shot(name, json.loads(path.read_bytes()))
                self.shot_files[name] = version

    def read_calls(self, events, run, *, background=False):
        run_start = run.get("started_ns", 0)
        for event in events.rows():
            ident, ns = event["id"], event["monotonic_ns"]
            if event["event"] == "call":
                if self.first_call is None and not background:
                    self.first_call = ns
                elapsed = 0 if background else ns - self.first_call
                label = self.labels.get(event["skill"], event["skill"])
                if event.get("purpose"):
                    label = "Qwen · " + event["purpose"]
                elif event.get("task_name"):
                    label = event["task_name"] + " · " + label
                self.calls[ident] = dict(id=ident, parent=event["parent"], step=event["step"],
                                         skill=event["skill"], name=label, task_name=event.get("task_name"),
                                         module=event["service"], at=round(elapsed * 1e-9, 3),
                                         started_at_ms=event.get("time_ns", run_start + elapsed) / 1e6,
                                         state="running", outputs=[])
                if background:
                    self.calls[ident]["background"] = True
            elif ident in self.calls:
                if background and event["time_ns"] < run_start:
                    # Only overlap a run with background work that was still active at its start.
                    del self.calls[ident]
                else:
                    self.calls[ident].update(state=event["event"], outputs=event.get("outputs", []),
                                             error=(event.get("error") or {}).get("message"))

    def dp3_active(self, run, recognition_log):
        if run.get("state") != "running" or run.get("skill") != "replay-taught-section":
            return False
        event = next((e.get("event") for e in reversed(recognition_log)
                      if e.get("phase") == "dp3" and e.get("run_id") == self.run_id
                      and e.get("step") == run.get("step")), None)
        return event == "dp3_started"

    def skill_calls(self, run, *, recognition_log=()):
        if self.convergence:
            try:
                for sample in self.convergence.rows():
                    if (isinstance(sample, dict) and isinstance(sample.get("step"), int)
                            and isinstance(sample.get("metric"), str)
                            and all(isinstance(sample.get(k), (int, float))
                                    for k in ("time_ns", "error_mm", "tolerance_mm"))):
                        self.convergence_by_step[sample["step"]] = sample
            except (OSError, ValueError):
                pass  # Optional telemetry must not interrupt the operator channel.
        correcting = self.dp3_active(run, recognition_log)
        terminal = run["state"] in {"stopped", "interrupted", "error", "complete"}
        diagnosing = run.get("diagnosis", {}).get("state") == "analyzing"
        result = []
        for call in sorted(self.calls.values(), key=lambda c: c["started_at_ms"]):
            if terminal and call["state"] == "running" and not call.get("background"):
                parent = self.calls.get(call["parent"], {})
                if not (diagnosing and (call["skill"] in {"diagnose-robot-motion", "capture-failure-observations"}
                                        or parent.get("skill") == "diagnose-robot-motion")):
                    call = dict(call, state="interrupted")
            if (correcting and call["step"] == run["step"] and not call.get("parent")
                    and call["skill"] == "replay-taught-section" and call["state"] == "running"):
                # Older operator extensions derive the title directly from task_name.
                title = (call.get("task_name") or call["name"]) + "（AI補正中）"
                call = dict(call, task_name=title, name=title)
            sample = self.convergence_by_step.get(call["step"])
            if (sample and not call.get("parent") and call["skill"] == "replay-taught-section"
                    and sample["time_ns"] >= call["started_at_ms"] * 1e6):
                limit = "安全上限" if sample["metric"] == "把持目標誤差" else "許容"
                text = (f'{sample["metric"]} {sample["error_mm"]:.1f} mm'
                        f'／{limit} {sample["tolerance_mm"]:.1f} mm')
                title = (call.get("task_name") or call["name"]) + "（" + text + "）"
                call = dict(call, task_name=title, name=title)
            result.append(call)
        return result

    def update(self, run, *, recognition_log=()):
        if run.get("run_id") != self.run_id:
            self.reset(run.get("run_id"))
        table, origin = self.ref["anchors"]["table"], "reference"
        completed_frame = run.get("reference_start_frame", 0)
        for item in run.get("results", []):
            outputs = item.get("outputs", {})
            for name in GRASP_TARGETS:
                self.remember_shot(name, outputs.get("fixed_" + name))
            initial = outputs.get("initial_kensui") or outputs.get("initial_tools", {}).get("kensui")
            self.remember_shot("kensui", initial)
            completed_frame = item.get("last_frame", outputs.get("last_motion_receipt", {}).get("frame", completed_frame))
            for key in ("initial","verified","handover"):
                if key in outputs and "anchors" in outputs[key]:
                    table, origin = outputs[key]["anchors"]["table"], key
                    self.remember_shot("bowl", outputs[key].get("fixed_bowl"))
        if self.directory and run.get("mode") == "live":
            self.read_grasps()
        if self.motion:
            for row in self.motion.rows():
                self.latest = row
                if row.get("segment_id"):
                    self.last_segment = row
        if self.events:
            self.read_calls(self.events, run)
        self.read_calls(self.background_events, run, background=True)
        # Older executors logged a returned kinematic report as a successful call.
        report = run.get("preflight", {})
        if (run.get("state") == "error" and (run.get("error") or {}).get("code") == "motion_preflight_failed"
                and report.get("state") == "failed"):
            checks = [c for c in self.calls.values() if c["skill"] == "check-motion-plan"]
            if len(checks) == 1 and checks[0]["state"] == "return":
                checks[0].update(state="error", error=report.get("message") or run.get("message"))
        self.reference_frame = max(self.reference_frame, completed_frame)
        plan, prediction = [], None
        if run.get("state") == "running" and run.get("step"):
            directory = self.directory / f"step-{run['step']}"
            plan = self.remaining_section(directory)
            # DP3 interrupts a taught section without changing the executor skill.
            # Its last prediction file remains on disk throughout closure and carry.
            if run.get("skill") in self.dp_skills or self.dp3_active(run, recognition_log):
                plan = []
                path = directory / "operator-prediction.json"
                if path.is_file():
                    prediction = json.loads(path.read_bytes())
                    if prediction.get("reference_frame") is not None:
                        self.reference_frame = max(self.reference_frame, prediction["reference_frame"])
        ik = None
        if run.get("step") and run.get("skill") in self.dp_skills:
            ik = self.segment_ik(self.directory / f"step-{run['step']}" / "ik-commands.jsonl")
        latest = self.latest
        return dict(run_id=self.run_id, frame=self.ref["ee_frame"], step=run.get("step"), reference_frame=self.reference_frame,
                    measured=latest["measured"] if latest else self.ref["commands_rad"][0], table=table,
                    joint_source="feedback" if latest else "reference", table_source=origin,
                    measured_monotonic_ns=latest.get("measured_ns", latest.get("monotonic_ns")) if latest else None,
                    command_monotonic_ns=latest.get("monotonic_ns") if latest else None,
                    measured_ee=self.ee(latest["measured"]) if latest else [],
                    targets=self.ee(latest["command"]) if latest else [], ik_command=ik,
                    trail=[], plan=plan, prediction=prediction)

    def segment_ik(self, path):
        if self.ik_log is None or self.ik_log.path != path:
            self.ik_log = Tail(path)
            self.ik_endpoint = None
        for row in self.ik_log.rows():
            hand = ("right", "left").index(row["side"])
            xyz = self.solver.forward(np.asarray(row["joints"]))[hand, :3, 3]
            self.ik_endpoint = dict(segment_id=row["segment_id"], side=row["side"],
                                    target_xyz_m=row["target_xyz_m"], command_xyz_m=xyz.tolist(),
                                    position_error_m=float(np.linalg.norm(xyz - row["target_xyz_m"])))
            if row.get("source") == "log_replay":
                self.ik_endpoint["source"] = "log_replay"
            if "tracking_tolerance_m" in row:
                self.ik_endpoint["tracking_tolerance_m"] = row["tracking_tolerance_m"]
        if self.ik_endpoint and self.last_segment and self.ik_endpoint["segment_id"] == self.last_segment["segment_id"]:
            return self.ik_endpoint
        return None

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
