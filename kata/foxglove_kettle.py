"""Display the kettle body used by the live grasp, then carry it with measured left-hand motion."""
import numpy as np
from scipy.spatial.transform import Rotation

from .foxglove_scene import Tail
from .tool_pose import kettle_scale


class KettleGraspView:
    def __init__(self, shot, spec, interval, directory, solver):
        self.shot, self.directory, self.solver = shot, directory, solver
        self.center = np.asarray(shot["xyz_m"], dtype=float)
        radii = np.asarray(shot["quality"]["body_radii_m"], dtype=float)
        if (self.center.shape != (3,) or radii.shape != (3,) or not np.isfinite([self.center, radii]).all()
                or np.any(radii <= 0)):
            raise ValueError("Invalid kettle body measurement")
        scale = kettle_scale(spec, radii)
        self.radii = radii
        self.base = dict(id="kettle", label=spec["label"], landmark="body_center", observation_source="fixed_depth",
                         observed_ns=str(shot["timestamp_ns"]), session=str(shot["session_id"]),
                         sequence=str(shot["sequence"]), model_anchor_m=(scale * spec["body_center_m"]).tolist(),
                         model_size_m=(scale * spec["size_m"]).tolist(), orientation_constraint="ambiguous")
        self.orientation = None
        pose = shot["quality"].get("display_pose", {})
        if "orientation_xyzw" in pose:
            self.set_orientation(pose["orientation_xyzw"], pose["orientation_constraint"], pose["method"], shot["timestamp_ns"])
        self.grasp, self.release = interval[2:] if interval else (None, None)
        self.journal = Tail(directory / "robot-io.jsonl")
        self.indexed_step = 0
        self.segments = {}
        self.grip = None
        self.last_pose = None
        self.last_step = self.last_stamp = None
        self.released = False

    def set_orientation(self, quaternion, constraint, method, stamp):
        q = np.asarray(quaternion, dtype=float)
        if q.shape == (4,) and np.isfinite(q).all() and abs(np.linalg.norm(q) - 1) < .01:
            self.orientation = Rotation.from_quat(q).as_matrix()
            self.base.update(orientation_constraint=constraint, orientation_source=method,
                             orientation_observed_ns=str(stamp))

    def observe_heading(self, obj, scene):
        # A visible spout in the continuous RGB-D fit can resolve an occluded
        # depth-only heading. Pair only a current, spatially matching body.
        if (not obj or self.grip is not None or self.base["orientation_constraint"] == "full"
                or obj.get("orientation_constraint") != "full" or obj.get("position_source") != "observed"
                or obj.get("orientation_source") not in {"mesh_landmarks", "mesh_fit", "depth_spout"}
                or self.grasp is not None and scene.get("reference_frame", 0) >= self.grasp):
            return
        stamp = int(obj["orientation_observed_ns"])
        if abs(stamp - int(self.shot["timestamp_ns"])) > 600_000_000 and obj["orientation_source"] == "mesh_fit":
            return
        if stamp < int(self.shot["timestamp_ns"]) - 600_000_000:
            return
        r = Rotation.from_quat(obj["orientation_xyzw"])
        body = np.asarray(obj["position_m"]) + r.apply(self.base["model_anchor_m"])
        if np.linalg.norm(body - self.center) <= .045:
            self.set_orientation(r.as_quat(), "full", obj["orientation_source"], stamp)

    def read_motion(self, step):
        """Read only feedback from the executed grip/carry sections, including after a bridge restart."""
        if self.grasp is None:
            return
        while self.indexed_step < step:
            index = self.indexed_step + 1
            path = self.directory / f"step-{index}" / "operator-section.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as section:
                    first, times = int(section["first_frame"]), section["times"]
                    last = first + len(times) - 1
                    if first >= 0 and first <= self.release and last >= self.grasp:
                        begin = float(times[max(0, self.grasp-first)])
                        end = float(times[self.release-first]) if last >= self.release else None
                        self.segments[str(section["segment_id"])] = (index, begin, first <= self.grasp, end)
            elif index == step:
                break  # The current step may still be preparing its trajectory.
            self.indexed_step = index
        if self.released or not self.segments or self.indexed_step < step:
            return
        latest = None
        for row in self.journal.rows():
            section = self.segments.get(row.get("segment_id"))
            if self.grip is not None and row.get("segment_id") and row.get("phase") in {"kettle_return_lower", "kettle_return_align", "kettle_return_release"}:
                index = section[0] if section else step
                section = (index, 0., False, 0. if row["phase"] == "kettle_return_release" else None)
            if section is None or row.get("measured_ns") is None:
                continue
            index, begin, contains_grip, end = section
            elapsed = row["elapsed"]
            stamp = int(row["measured_ns"])
            if (elapsed < begin or stamp <= int(self.shot["monotonic_ns"])
                    or not 0 <= int(row["monotonic_ns"]) - stamp <= 400_000_000):
                continue
            if self.grip is None:
                if not contains_grip or elapsed - begin > .2:
                    continue
                self.grip = self.solver.forward(np.asarray(row["measured"]))[1]
            if end is None or elapsed <= end + .2:
                latest = row["measured"]
                self.last_step, self.last_stamp = index, stamp
            if end is not None and elapsed >= end:
                self.released = True
                break
        if latest is not None:
            palm = self.solver.forward(np.asarray(latest))[1]
            rotation = palm[:3, :3] @ self.grip[:3, :3].T
            self.last_pose = palm[:3, 3] + rotation @ (self.center - self.grip[:3, 3]), rotation

    def object(self, run, scene, now_ns):
        step = run.get("step", 0)
        self.read_motion(step)
        center, delta, source = self.center, np.eye(3), "observed"
        if self.last_pose is not None:
            center, delta = self.last_pose
            following = (not self.released and step == self.last_step and run.get("state") == "running"
                         and 0 <= now_ns - self.last_stamp <= 400_000_000)
            source = "hand_estimate" if following else "last_estimate"
        elif self.grasp is not None and scene.get("reference_frame", 0) > self.grasp:
            source = "last_seen"
        rotation = delta @ self.orientation if self.orientation is not None else delta
        extent = np.sqrt((rotation**2) @ (self.radii**2))
        obj = dict(self.base, position_m=center.tolist(), bounds_m=[(center-extent).tolist(), (center+extent).tolist()],
                   position_source=source)
        if self.orientation is not None or self.last_pose is not None:
            obj["orientation_xyzw"] = Rotation.from_matrix(rotation).as_quat().tolist()
        if source != "observed":
            obj["orientation_source"] = source
        return obj
