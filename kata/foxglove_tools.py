"""Read-only operator poses, with an independent lifetime for every physical utensil."""
import json
from pathlib import Path
import time
from uuid import UUID

import numpy as np
from scipy.spatial.transform import Rotation

from .display_pose import DisplayToolPoses
from .foxglove_kettle import KettleGraspView
from .object_timeline import RecordedTools, grasp_intervals, held_at
from .tool_tracking import ToolTracks


GRASP_MODELS = {"kensui": ("black_bowl", "rim_center"),
                "bowl": ("tea_bowl", "bowl_center"), "chakin": ("tea_cloth", "cloth_center"),
                "chasen": ("tea_whisk", "whisk_upper_center"), "kettle": ("kettle", "body_center"),
                "caddy": ("tea_caddy", "lid_center")}


MAX_UNHELD_CLEARANCE_M = .08


def floating(obj, table, holding):
    """Check the lowest corner of the oriented model box against the tabletop."""
    if obj["id"] in holding or obj.get("position_source") == "hand_estimate" or "position_m" not in obj:
        return False
    normal, origin = table[:3, 2], table[:3, 3]
    size = obj.get("model_size_m")
    if size is not None:
        local = normal
        if obj.get("orientation_xyzw") is not None:
            local = Rotation.from_quat(obj["orientation_xyzw"]).inv().apply(normal)
        # position_m can locate the rim or body instead of the model origin.
        center_height = normal @ (np.asarray(obj["position_m"]) - origin)
        center_height -= local @ obj.get("model_anchor_m", [0., 0., 0.])
        gap = center_height - abs(local) @ size / 2
    elif obj.get("bounds_m") is not None:
        low, high = np.asarray(obj["bounds_m"])
        gap = normal @ (np.where(normal >= 0, low, high) - origin)
    else:
        return False
    return bool(gap > MAX_UNHELD_CLEARANCE_M)


def observed_pose(obj, stamp):
    q = np.asarray(obj.get("orientation_xyzw"), dtype=float)
    if q.shape == (4,) and np.isfinite(q).all() and abs(np.linalg.norm(q) - 1) < .01:
        return dict(obj, timestamp_ns=stamp, orientation_constraint=obj.get("orientation_constraint", "ambiguous"))


class OperatorTools:
    def __init__(self, reference, solver, library=Path("/kata/library"), archives=Path("/reference/operator-scenes"),
                 shm=Path("/dev/shm"), runs=Path("/runs")):
        self.reference, self.solver, self.library, self.archives = reference, solver, library, archives
        self.directory = library / "operator-tools"
        self.path = shm / "kata-tool-observations.json"
        self.runs = runs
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
        self.kettle_grasp = self.kettle_camera = None
        self.consumed_shots = {}
        self.camera_hits = set()
        self.depth_landmarks = None
        self.frame_key = self.anchor_stamp = None
        if continuous_camera:
            self.tracks.hands.clear()
            self.tracks.reacquire.clear()
        else:
            self.session = self.last_camera_stamp = self.last_kettle_rotation = None
            self.session_stamp = 0
            self.tracks = ToolTracks(dict(self.catalog))
            self.display = DisplayToolPoses(self.catalog)
        self.intervals = grasp_intervals(identity[1], self.library, self.reference) if identity[0] == "live" else []
        self.packet = dict(objects=[])
        self.tracking_packet = self.packet
        self.next_send = 0.

    def add_anchor(self, anchor, hits, times, poses):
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
            ident = obj["id"] if obj["id"] not in {"cup", "right_cup", "left_cup", "handover_cup"} else "tea_bowl"
            p = np.asarray(obj.get("position_m"), dtype=float)
            if p.shape != (3,) or not np.isfinite(p).all() or int(times.get(ident, 0)) > int(stamp):
                continue
            if ident not in self.tracks.catalog:
                bounds = np.asarray(obj.get("bounds_m"), dtype=float)
                if bounds.shape != (2,3) or not np.isfinite(bounds).all() or not np.all(bounds[1] > bounds[0]):
                    continue
                self.tracks.catalog[ident] = dict(label=obj["label"], size_m=bounds[1]-bounds[0])
            hits[ident], times[ident] = p, stamp
            fit = observed_pose(obj, stamp)
            if fit:
                poses[ident] = fit

    def valid_shot(self, name, shot, run):
        if not shot or name not in GRASP_MODELS:
            return False
        legacy_bowl = name == "bowl" and "target" not in shot and "landmark" not in shot
        sources = {"bowl": ("fixed_depth", "fixed_sam3"), "kensui": ("fixed_depth", "fixed_rgb_plane")}
        return (shot.get("run_id") == run.get("run_id") and shot.get("frame") == self.reference["ee_frame"]
                and shot.get("camera") == "d435" and shot.get("source") in sources.get(name, ("fixed_depth",))
                and (legacy_bowl or (shot.get("target"), shot.get("landmark")) == (name, GRASP_MODELS[name][1]))
                and shot.get("side") in (("left",) if name in ("kettle", "kensui") else ("left", "right"))
                and shot.get("session_id") and int(shot["sequence"]) > 0 and int(shot["timestamp_ns"]) > 0)

    def add_grasps(self, shots, hits, times, poses):
        accepted = set()
        for name, shot in shots.items():
            model = GRASP_MODELS[name][0]
            stamp = str(shot["timestamp_ns"])
            if name == "kettle" or self.consumed_shots.get(name) == stamp:
                continue
            self.consumed_shots[name] = stamp
            # A reconnect can see a historical grasp and a much newer camera fix together.
            if name != "kensui" and model in hits and int(times[model]) - int(stamp) > 600_000_000:
                continue
            center = np.asarray(shot["xyz_m"], dtype=float)
            if center.shape != (3,) or not np.isfinite(center).all():
                continue
            fit = observed_pose(shot.get("quality", {}).get("display_pose", {}), stamp)
            if name == "kensui":
                # The planner measures the rim. The GLB origin is halfway down the bowl.
                center = center - [0., 0., self.catalog[model]["size_m"][2] / 2]
                fit = dict(orientation_xyzw=[0., 0., 0., 1.], orientation_constraint="axis_only",
                           method="table_support", timestamp_ns=stamp)
                self.display.rotations.pop(model, None)
            if fit:
                if "model_anchor_m" in fit:
                    center = center - Rotation.from_quat(fit["orientation_xyzw"]).apply(fit["model_anchor_m"])
                poses[model] = fit
            hits[model], times[model] = center, stamp
            accepted.add(model)
            self.display.positions.pop(model, None)
            if fit and fit["orientation_constraint"] in ("full", "symmetric"):
                self.display.rotations.pop(model, None)
        return accepted

    def live(self, run, scene, anchor, shots):
        try:
            raw = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            raw = None
        fresh = raw and 0 <= time.monotonic_ns() - int(raw["monotonic_ns"]) <= 600_000_000
        shots = {name: shot for name, shot in shots.items() if self.valid_shot(name, shot, run)}
        cameras = [(int(s["timestamp_ns"]), str(s["session_id"])) for s in shots.values()]
        if fresh:
            cameras.append((int(raw["timestamp_ns"]), str(raw["session"])))
        stamp, session = max(cameras, key=lambda row: row[0], default=(0, None))
        if session is not None and stamp >= self.session_stamp and self.session != session:
            self.tracks = ToolTracks(dict(self.catalog))
            self.display = DisplayToolPoses(self.catalog)
            self.session, self.frame_key, self.last_camera_stamp = session, None, None
            self.consumed_shots.clear()
            self.kettle_grasp = self.kettle_camera = self.last_kettle_rotation = None
        self.session_stamp = max(self.session_stamp, stamp)
        fresh = fresh and str(raw["session"]) == self.session
        shots = {name: s for name, s in shots.items() if str(s["session_id"]) == self.session}
        self.depth_landmarks = raw.get("landmarks") if fresh else None
        if self.depth_landmarks:
            # A new measured rim supersedes the startup rim. A template alone never does.
            if "kensui" in self.depth_landmarks and "kensui" in shots and int(shots["kensui"]["timestamp_ns"]) < stamp:
                shots.pop("kensui")
        key = (raw["session"],raw["sequence"]) if fresh else None
        holding = held_at(self.intervals, scene.get("reference_frame", 0)) if run.get("state") == "running" else {}
        new_frame = fresh and self.frame_key != key
        new_anchor = anchor.get("timestamp_ns") and anchor["timestamp_ns"] != self.anchor_stamp
        new_grasp = any(name != "kettle" and self.consumed_shots.get(name) != str(s["timestamp_ns"])
                        for name, s in shots.items())
        if fresh and not new_frame and not new_anchor and not new_grasp and not holding:
            return self.tracking_packet
        hits, times, palms, poses = {}, {}, {}, {}
        if not fresh or new_frame:
            self.camera_hits.clear()
        if new_frame:
            self.last_camera_stamp = raw["timestamp_ns"]
            self.kettle_camera = None
            for ident, center in raw["centers"].items():
                p = np.asarray(center, dtype=float)
                if ident in self.catalog and p.shape == (3,) and np.isfinite(p).all():
                    self.camera_hits.add(ident)
                    hits[ident], times[ident] = p, self.last_camera_stamp
                    fit = raw.get("poses", {}).get(ident)
                    if fit and (pose := observed_pose(fit, self.last_camera_stamp)):
                        if ident == "kettle" and pose.get("method") == "mesh_fit":
                            # A body fit alone cannot distinguish the spout from the handle.
                            pose["orientation_constraint"] = "ambiguous"
                        poses[ident] = pose
                        if ident == "kettle":
                            self.kettle_camera = dict(pose, position_m=p.tolist(), position_source="observed",
                                                      orientation_source=pose["method"], orientation_observed_ns=self.last_camera_stamp)
        self.add_anchor(anchor, hits, times, poses)
        before_pick = not any(name == "black_bowl" and scene.get("reference_frame", 0) >= start
                              for name, _, start, _ in self.intervals)
        if "kensui" in shots and before_pick:
            # The independent template detector must not replace the selected pour target.
            for data in (hits, times, poses):
                data.pop("black_bowl", None)
        accepted = self.add_grasps(shots, hits, times, poses)
        clock = int(raw["monotonic_ns"]) if fresh else time.monotonic_ns()
        feedback_time = int(scene.get("measured_monotonic_ns") or 0)
        if holding and scene.get("joint_source") == "feedback" and abs(clock-feedback_time) <= 400_000_000:
            palms = dict(zip(("right","left"), self.solver.forward(np.asarray(scene["measured"]))))
        self.frame_key = key
        stamp = max((str(s) for s in [self.last_camera_stamp, *times.values()] if s), key=int, default=None)
        if palms and not fresh:
            stamp = str(time.time_ns() - (time.monotonic_ns()-feedback_time))
        objects = self.tracks.update(hits, stamp, palms, holding, observation_times=times, poses=poses, accepted=accepted)
        shown = self.display.update(objects, stamp, holding)
        for obj in shown:
            if (obj["id"] == "black_bowl" and "kensui" in shots and before_pick
                    and obj["observed_ns"] == str(shots["kensui"]["timestamp_ns"])
                    and obj["position_source"] in ("observed", "last_seen")):
                obj.update(position_m=shots["kensui"]["xyz_m"], landmark="rim_center",
                           model_anchor_m=[0., 0., self.catalog["black_bowl"]["size_m"][2] / 2])
        self.tracking_packet = dict(timestamp_ns=stamp, objects=shown,
                                    hand_pose_source="measured_joints")
        return self.tracking_packet

    def grasp_objects(self, run, scene, packet, shot):
        if not self.valid_shot("kettle", shot, run) or str(shot["session_id"]) != self.session:
            return packet
        try:
            generic = next((obj for obj in packet["objects"] if obj["id"] == "kettle"), None)
            if (generic and self.depth_landmarks and "kettle" in self.depth_landmarks
                    and generic["position_source"] == "observed" and run.get("state") != "running"
                    and int(generic["observed_ns"]) > int(shot["timestamp_ns"])):
                return packet
            if self.kettle_grasp is None or self.kettle_grasp.shot != shot:
                interval = next((row for row in self.intervals if row[:2] == ("kettle", "left")), None)
                self.kettle_grasp = KettleGraspView(shot, self.catalog["kettle"], interval,
                                                    self.runs / str(UUID(run["run_id"])), self.solver)
                view = self.kettle_grasp
                if view.base["orientation_constraint"] != "full" and self.last_kettle_rotation is not None:
                    view.orientation = self.last_kettle_rotation
            self.kettle_grasp.observe_heading(self.kettle_camera, scene)
            kettle = self.kettle_grasp.object(run, scene, time.monotonic_ns())
            if (generic and generic.get("position_source") == "observed" and
                    (kettle["position_source"] == "last_seen" or self.kettle_grasp.released)):
                release = self.kettle_grasp.last_stamp or int(shot["monotonic_ns"])
                if int(generic["observed_ns"]) > int(shot["timestamp_ns"]) + release - int(shot["monotonic_ns"]):
                    return packet
            if (kettle["position_source"] == "observed" and self.last_camera_stamp
                    and int(self.last_camera_stamp) > int(kettle.get("orientation_observed_ns", 0))
                    and (not self.kettle_camera or self.kettle_camera["orientation_constraint"] != "full")):
                # The grasp snapshot is still the pose reference, not new evidence of a visible spout.
                kettle["orientation_source"] = "last_seen"
            if kettle:
                return dict(packet, objects=[o for o in packet["objects"] if o["id"] != "kettle"] + [kettle])
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            return dict(packet, error=f"やかんの把持位置を表示できません: {exc}")
        return packet

    def depth_object(self, obj):
        """Expose the measured landmark while keeping the rendered model at its tracked origin."""
        model = obj["id"]
        if (self.depth_landmarks is None or obj.get("position_source") != "observed"
                or int(obj["observed_ns"]) != int(self.last_camera_stamp or 0)):
            return obj
        targets = {"tea_bowl": ("right-cup", "left-cup"), "black_bowl": ("kensui",),
                   "tea_whisk": ("chasen",), "tea_cloth": ("chakin",), "tea_caddy": ("caddy",),
                   "kettle": ("kettle",), "round_tray": ("round_tray",)}
        if model not in targets:
            return obj
        name = next((k for k in targets[model] if k in self.depth_landmarks), None)
        if name is None:
            return dict(obj, label=obj["label"] + "（表示のみ）", position_recognized=False)
        center = np.asarray(self.depth_landmarks[name], dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            return dict(obj, position_recognized=False)
        orientation = Rotation.from_quat(obj.get("orientation_xyzw", [0., 0., 0., 1.]))
        offset = orientation.inv().apply(center - obj["position_m"]) + obj.get("model_anchor_m", [0., 0., 0.])
        label = obj["label"]
        if name == "caddy" and "round_tray" not in self.depth_landmarks:
            label += "（丸盆未確認）"
        return dict(obj, label=label, position_m=center.tolist(), model_anchor_m=offset.tolist(),
                    observation_source="continuous_depth", depth_target=name)

    def recognized(self, obj, now_ns):
        # A selected rim/body anchor can outlive the frame that measured it.
        # Keep the calibrated anchor only while the camera still sees that tool.
        stamp = int(obj["observed_ns"])
        current = int(self.last_camera_stamp or 0)
        if obj["id"] in self.camera_hits and (stamp == current or obj.get("landmark")):
            return True
        # An independent grasp/anchor observation may arrive between camera frames.
        return (stamp > current and obj["position_source"] == "observed"
                and 0 <= now_ns - stamp <= 600_000_000)

    def poll(self, channel, run, mode, scene, anchor=None, *, grasp_shots=None):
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
                shots = grasp_shots or {}
                packet = self.live(run, scene, anchor if anchor.get("run_id") == ident[2] and anchor.get("mode") == "live" else {}, shots)
                packet = self.grasp_objects(run, scene, packet, shots.get("kettle"))
                now_ns = time.time_ns()
                packet = dict(packet, objects=[self.depth_object(dict(obj, position_recognized=self.recognized(obj, now_ns)))
                                               for obj in packet["objects"]])
                # Keep the last displayed attitude across shot replacement, including
                # when the grasp detector was the only camera to resolve the spout.
                for obj in packet["objects"]:
                    if obj["id"] == "kettle" and "orientation_xyzw" in obj:
                        self.last_kettle_rotation = Rotation.from_quat(obj["orientation_xyzw"]).as_matrix()
            table = np.asarray(scene.get("table"), dtype=float)
            if table.shape == (4, 4) and np.isfinite(table).all():
                intervals = self.recording.intervals if mode == "recorded" else self.intervals
                holding = held_at(intervals, scene.get("reference_frame", 0)) if mode == "recorded" or run.get("state") == "running" else {}
                packet = dict(packet, objects=[obj for obj in packet["objects"] if not floating(obj, table, holding)])
        except (OSError, ValueError, KeyError, IndexError) as exc:
            packet = dict(objects=[], error=str(exc))
        now = time.monotonic()
        if packet != self.packet or now >= self.next_send:
            self.packet = packet
            channel.log(dict(packet, frame=self.reference["ee_frame"], run_id=ident[2], mode=mode,
                             camera="D435", phase="tracking"))
            self.next_send = now + 1.0
