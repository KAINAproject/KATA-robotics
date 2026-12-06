"""Read-only operator poses, with an independent lifetime for every physical utensil."""
import json
from pathlib import Path
import time

import numpy as np

from .display_pose import DisplayToolPoses
from .object_timeline import RecordedTools, grasp_intervals, held_at
from .tool_tracking import ToolTracks


class OperatorTools:
    def __init__(self, reference, solver, library=Path("/kata/library"), archives=Path("/reference/operator-scenes"),
                 shm=Path("/dev/shm")):
        self.reference, self.solver, self.library, self.archives = reference, solver, library, archives
        self.directory = library / "operator-tools"
        self.path = shm / "kata-tool-observations.json"
        self.catalog = json.loads((self.directory / "catalog.json").read_bytes())
        self.identity = self.task = self.recording = None
        self.packet = {}
        self.next_send = 0.

    def reset(self, identity):
        # A new skill run on the same physical camera is still the same tabletop.
        # Reset hand ownership, while keeping measured locations for occluded utensils.
        continuous_camera = (self.identity is not None and self.identity[0] == identity[0] == "live"
                             and self.session is not None)
        self.identity = identity
        self.frame_key = self.anchor_stamp = None
        if continuous_camera:
            self.tracks.hands.clear()
            self.tracks.reacquire.clear()
        else:
            self.session = self.last_camera_stamp = None
            self.tracks = ToolTracks(dict(self.catalog))
            self.display = DisplayToolPoses(self.catalog)
        self.intervals = grasp_intervals(identity[1], self.library, self.reference) if identity[0] == "live" else []
        self.packet = dict(objects=[])
        self.next_send = 0.

    def add_anchor(self, anchor, hits, times):
        # A skill may localize an additional registered mesh, or refine the current
        # cup using full-resolution depth. Never reapply a past step on each frame.
        stamp = anchor.get("timestamp_ns")
        if not stamp or not str(stamp).isdigit() or self.anchor_stamp == stamp:
            return
        self.anchor_stamp = stamp
        if (anchor.get("session") and self.session and anchor["session"] != self.session
                or abs(time.time_ns()-int(stamp)) > 1_000_000_000):
            return
        for obj in anchor.get("objects", []):
            ident = obj["id"] if obj["id"] not in {"cup", "right_cup", "handover_cup"} else "tea_bowl"
            p = np.asarray(obj.get("position_m"), dtype=float)
            if p.shape != (3,) or not np.isfinite(p).all() or int(times.get(ident, 0)) > int(stamp):
                continue
            if ident not in self.tracks.catalog:
                bounds = np.asarray(obj.get("bounds_m"), dtype=float)
                if bounds.shape != (2,3) or not np.isfinite(bounds).all() or not np.all(bounds[1] > bounds[0]):
                    continue
                self.tracks.catalog[ident] = dict(label=obj["label"], size_m=bounds[1]-bounds[0])
            hits[ident], times[ident] = p, stamp

    def live(self, run, scene, anchor):
        try:
            raw = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            raw = None
        fresh = raw and 0 <= time.monotonic_ns() - int(raw["monotonic_ns"]) <= 600_000_000
        if fresh and self.session != raw["session"]:
            self.tracks = ToolTracks(dict(self.catalog))
            self.display = DisplayToolPoses(self.catalog)
            self.session, self.frame_key = raw["session"], None
        key = (raw["session"],raw["sequence"]) if fresh else None
        holding = held_at(self.intervals, scene.get("reference_frame", 0)) if run.get("state") == "running" else {}
        new_frame = fresh and self.frame_key != key
        new_anchor = anchor.get("timestamp_ns") and anchor["timestamp_ns"] != self.anchor_stamp
        if fresh and not new_frame and not new_anchor:
            return self.packet
        hits, times, palms, poses = {}, {}, {}, {}
        if new_frame:
            self.last_camera_stamp = raw["timestamp_ns"]
            for ident, center in raw["centers"].items():
                p = np.asarray(center, dtype=float)
                if ident in self.catalog and p.shape == (3,) and np.isfinite(p).all():
                    hits[ident], times[ident] = p, self.last_camera_stamp
                    fit = raw.get("poses", {}).get(ident)
                    if fit:
                        q = np.asarray(fit["orientation_xyzw"], dtype=float)
                        if q.shape == (4,) and np.isfinite(q).all() and abs(np.linalg.norm(q)-1) < .01:
                            poses[ident] = dict(fit, timestamp_ns=self.last_camera_stamp)
        self.add_anchor(anchor, hits, times)
        clock = int(raw["monotonic_ns"]) if fresh else time.monotonic_ns()
        feedback_time = int(scene.get("measured_monotonic_ns") or 0)
        if holding and scene.get("joint_source") == "feedback" and abs(clock-feedback_time) <= 400_000_000:
            palms = dict(zip(("right","left"), self.solver.forward(np.asarray(scene["measured"]))))
        self.frame_key = key
        stamp = self.last_camera_stamp
        if palms and not fresh:
            stamp = str(time.time_ns() - (time.monotonic_ns()-feedback_time))
        objects = self.tracks.update(hits, stamp, palms, holding, observation_times=times, poses=poses)
        return dict(timestamp_ns=stamp, objects=self.display.update(objects, stamp, holding),
                    hand_pose_source="measured_joints")

    def poll(self, channel, run, mode, scene, anchor=None):
        task = run.get("task") or "sadocupyakan-v2"
        ident = (mode, task, run.get("run_id"))
        try:
            if self.identity != ident:
                self.reset(ident)
            if mode == "recorded":
                if self.task != task or self.recording is None:
                    intervals = grasp_intervals(task, self.library, self.reference)
                    self.recording = RecordedTools(task, self.directory, self.archives,
                                                   intervals=intervals, catalog=self.catalog)
                    self.task = task
                packet = self.recording.sample(scene.get("reference_frame", 0)) if "fault" not in scene else None
                packet = packet or dict(objects=[], error="教示時刻に対応する物体位置を待っています")
            else:
                anchor = anchor or {}
                packet = self.live(run, scene, anchor if anchor.get("run_id") == ident[2] and anchor.get("mode") == "live" else {})
        except (OSError, ValueError, KeyError, IndexError) as exc:
            packet = dict(objects=[], error=str(exc))
        now = time.monotonic()
        if packet != self.packet or now >= self.next_send:
            self.packet = packet
            channel.log(dict(packet, frame=self.reference["ee_frame"], run_id=ident[2], mode=mode,
                             camera="D435", phase="tracking"))
            self.next_send = now + 1.0
