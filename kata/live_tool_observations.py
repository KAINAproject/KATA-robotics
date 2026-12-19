"""Continuously measure visible tea utensils in the Perception container's live camera ring."""
from copy import deepcopy
import json
import logging
import time
from functools import partial
from pathlib import Path
from threading import Condition, Event, Thread

import cv2
import numpy as np
from kaina_policy.foreground_pointcloud import depth_rays
from kaina_policy.integrations.table_geometry import rotation_from_camera
from policies.reference_replay.pick_place_vision import SAMPLE_STRIDE, depth_height_image, localize_depth_cup, localize_depth_kettle
from scipy.spatial.transform import Rotation

from .d435_view import latest_rgbd_slot, read_d435
from .detection import NoTarget
from .live_caddy import LiveCaddy
from .operator_observation import camera_mount, display_surface
from .tool_pose import ToolPoseEstimator, kettle_scale
from .tool_tracking import TabletopDetector, caddy_tray_center
from .utensil_depth import localize_utensil, kensui_pour_rim


class DepthTools:
    """Apply the grasp depth geometry to the operator's frame, even between grasps."""
    def __init__(self, library, reference, catalog, caddy):
        self.caddy = caddy
        self.catalog = catalog
        profiles = {name: json.loads((library / f"{name}-grasp-d435.json").read_bytes())
                    for name in ("cup", "kettle", "utensil")}
        self.frame = profiles["cup"]["ee_frame"]
        self.kensui = json.loads((library / "profiles/sadocomplete.json").read_bytes())["kensui_grasp"]["d435"]
        self.mount = camera_mount(profiles["cup"], reference)
        self.rules = {name: profile["planning"] for name, profile in profiles.items()}
        if any(profile["ee_frame"] != self.frame or not np.allclose(self.mount, camera_mount(profile, reference))
               for profile in profiles.values()):
            raise ValueError("Grasp depth cameras use different mounts")

    def observe(self, frame, hits, poses):
        measurements = {}
        grids = {}
        bowls = []
        for model, profile, detector, options in (
                ("tea_bowl", "cup", localize_depth_cup, {"handover": False}),
                ("tea_bowl", "cup", localize_depth_cup, {"handover": True}),
                ("kettle", "kettle", localize_depth_kettle, {}),
                ("tea_cloth", "utensil", localize_utensil, {"target": "chakin"}),
                ("tea_whisk", "utensil", localize_utensil, {"target": "chasen"})):
            rules = self.rules[profile]
            workspace = tuple(map(tuple, rules["workspace_xy_m"]))
            if workspace not in grids:
                try:
                    grids[workspace] = depth_height_image(frame, self.mount, rules)
                except NoTarget:
                    grids[workspace] = None
            if grids[workspace] is None:
                continue
            try:
                center, quality = detector(frame, self.mount, rules, images=grids[workspace],
                                           on_surface=partial(display_surface, model), **options)
            except NoTarget:
                continue
            if model == "tea_bowl":
                key = "handover_cup" if options["handover"] else "right_cup"
                bowls.append((center[key][:3, 3], quality, "left-cup" if options["handover"] else "right-cup"))
            else:
                measurements[options.get("target", "kettle")] = (center, quality)
                self.add(model, center, quality, hits, poses)
        cup_workspace = tuple(map(tuple, self.rules["cup"]["workspace_xy_m"]))
        grid = grids[cup_workspace]
        if grid is not None:
            try:
                rim, quality = kensui_pour_rim(frame, self.mount, self.rules["cup"], self.kensui, images=grid)
            except NoTarget:
                pass
            else:
                measurements["kensui"] = (rim, quality)
                hits["black_bowl"] = rim - [0., 0., self.catalog["black_bowl"]["size_m"][2] / 2]
            try:
                fit = self.caddy.locate(grid, frame["color_bgr"], hits.get("tea_whisk"))
            except NoTarget:
                fit = None
            if fit is not None:
                lid = np.asarray(fit["lid_xyz_m"])
                hits["tea_caddy"] = np.asarray(fit["position_m"])
                poses["tea_caddy"] = fit
                offset = Rotation.from_quat(fit["orientation_xyzw"]).inv().apply(lid - hits["tea_caddy"])
                quality = dict(table_plane=grid[-1], display_pose=dict(fit, model_anchor_m=offset.tolist()))
                size = self.catalog["round_tray"]["size_m"]
                tray = caddy_tray_center(frame["color_bgr"][::SAMPLE_STRIDE, ::SAMPLE_STRIDE],
                                         depth_rays(frame["calibration"], stride=SAMPLE_STRIDE),
                                         self.mount, grid[-1], size)
                if tray is None and "round_tray" in hits:
                    tray = hits["round_tray"] + np.asarray(grid[-1]["normal"]) * size[2] / 2
                if tray is not None and np.isfinite(tray).all() and np.linalg.norm(tray[:2]-lid[:2]) <= size[0]/2:
                    quality["tray_center_xyz_m"] = tray.tolist()
                    hits["round_tray"] = tray - np.asarray(grid[-1]["normal"]) * size[2] / 2
                measurements["caddy"] = (lid, quality)
        # The two search regions overlap at handover. Publish one physical bowl.
        if bowls and (len(bowls) == 1 or np.linalg.norm(bowls[0][0] - bowls[1][0]) < .008):
            self.add("tea_bowl", *bowls[0][:2], hits, poses)
            for center, quality, target in bowls:
                measurements[target] = (center, quality)
        return measurements

    def add(self, model, center, quality, hits, poses):
        pose = quality.get("display_pose")
        if not pose:
            hits[model] = center
            return
        pose = dict(pose)
        spec = self.catalog[model]
        anchor = pose.pop("model_anchor_m", [0., 0., 0.])
        previous = poses.get(model)
        if model == "kettle":
            scale = kettle_scale(spec, quality["body_radii_m"])
            anchor = scale * spec["body_center_m"]
            if previous and previous["orientation_constraint"] == "full":
                body = hits[model] + Rotation.from_quat(previous["orientation_xyzw"]).apply(spec["body_center_m"])
                if (np.linalg.norm(body - center) < .045 and
                        (pose["orientation_constraint"] != "full" or previous["method"] == "mesh_landmarks")):
                    pose = dict(previous)
            pose["model_size_m"] = (scale * spec["size_m"]).tolist()
        elif previous and previous["orientation_constraint"] != "ambiguous" and pose["method"] == "table_support":
            pose = dict(previous)
        origin = center - Rotation.from_quat(pose["orientation_xyzw"]).apply(anchor)
        hits[model] = origin
        poses[model] = dict(pose, position_m=origin.tolist())


class LiveToolObservations:
    def __init__(self, reference=Path("/reference"), library=Path("/kata/library"), shm=Path("/dev/shm")):
        self.reference, self.library, self.shm = reference, library, shm
        self.done = Event()
        self.changed = Condition()
        self.latest = None
        self.worker = Thread(target=self.run, name="d435-tools", daemon=True)
        self.worker.start()

    def close(self):
        self.done.set()
        self.worker.join(timeout=3)

    def measurement(self, target, config, after_ns, stop):
        """Use only a current calibrated depth fit, never a rendered or extrapolated pose."""
        cameras = config["cameras"]
        if cameras["d435"] != "kaina_d435_frames":
            return None
        limit = cameras["max_age_ms"] * 1_000_000
        deadline = time.monotonic_ns() + min(limit + 200_000_000, 650_000_000)
        needs_tray = target == "caddy" and config.get("caddy_arm_reference", {}).get("tray_centerline")
        with self.changed:
            while True:
                if stop.is_set():
                    raise InterruptedError("停止しました")
                now = time.monotonic_ns()
                if self.latest is not None:
                    meta, fits, tools = self.latest
                    stamp = meta["monotonic_ns"]
                    if (stamp > after_ns and 0 <= now - stamp <= limit and target in fits
                            and (not needs_tray or "tray_center_xyz_m" in fits[target][1])):
                        break
                if now >= deadline or self.done.is_set():
                    return None
                self.changed.wait(min(.05, (deadline - now) / 1e9))
        if config["ee_frame"] != tools.frame:
            return None
        if target == "kensui" and config["kensui_grasp"]["d435"] != tools.kensui:
            return None
        center, quality = fits[target]
        if center.shape != (3,) or not np.isfinite(center).all():
            return None
        try:
            with latest_rgbd_slot(self.shm / cameras["d435"], nonblocking=True) as slot:
                if (slot.key[0] != meta["session_id"] or slot.key[1] < meta["sequence"]
                        or slot.calibration.get("kata_replay") or time.monotonic_ns() - stamp > limit):
                    return None
        except (OSError, ValueError):
            return None
        return dict(meta), (center.copy(), dict(deepcopy(quality), continuous_depth=True))

    def run(self):
        try:
            detector = TabletopDetector(self.library / "operator-tools")
            estimator = ToolPoseEstimator(self.library / "operator-tools", detector.catalog)
            mount = json.loads((self.reference / "d435_mount.json").read_bytes())["camera"]
            table = np.array(json.loads((self.reference / "reference.json").read_bytes())["anchors"]["table"])
            # Only the live stream uses depth-first caddy recognition. Keep archived
            # template tracking independent of the full-resolution D435 depth grid.
            detector.templates.pop("tea_caddy", None)
            caddy = LiveCaddy(self.library, estimator.models["tea_caddy"], table)
            depth_tools = DepthTools(self.library, self.reference, detector.catalog, caddy)
            rotation = rotation_from_camera(mount)
        except (OSError, ValueError, KeyError):
            logging.exception("D435 operator object detector initialization")
            return
        key, fit_session, last_error = None, None, None
        path = self.shm / "kata-tool-observations.json"
        while not self.done.is_set():
            try:
                key, frame = read_d435(self.shm / "kaina_d435_frames", key, with_depth=True)
                if frame is not None:
                    stamp, mono, image, optical, depth = frame
                    xyz = optical @ rotation.T + mount["position"]
                    xyz[~np.isfinite(optical[...,2]) | (optical[...,2] < .15) | (optical[...,2] > 2)] = np.nan
                    if fit_session != key[0]:
                        estimator.reset()
                        fit_session = key[0]
                    surfaces, directions = {}, {}
                    hits = detector.detect(image, xyz, table, surfaces=surfaces, directions=directions)
                    poses = estimator.fit(hits, surfaces, table, directions)
                    for ident, pose in poses.items():
                        hits[ident] = np.asarray(pose["position_m"])
                    fits = {}
                    if depth is not None:
                        fits = depth_tools.observe(depth, hits, poses)
                        if (depth["width"], depth["height"]) != (1280, 720):
                            fits = {}
                    meta = dict(session_id=key[0], sequence=key[1], monotonic_ns=mono, timestamp_ns=stamp)
                    centers = {k: v.tolist() for k, (v, _) in fits.items()}
                    if "caddy" in fits and "tray_center_xyz_m" in fits["caddy"][1]:
                        centers["round_tray"] = fits["caddy"][1]["tray_center_xyz_m"]
                    data = dict(session=str(key[0]), sequence=str(key[1]), timestamp_ns=str(stamp),
                                monotonic_ns=str(mono), landmarks=centers,
                                centers={k:v.tolist() for k,v in hits.items()}, poses=poses)
                    encoded = json.dumps(data, allow_nan=False)
                    with self.changed:
                        self.latest = meta, fits, depth_tools
                        self.changed.notify_all()
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(encoded)
                    tmp.replace(path)
                    last_error = None
            except (OSError, ValueError, KeyError, cv2.error) as exc:
                if str(exc) != last_error:
                    logging.info("D435 operator objects: %s", exc)
                    last_error = str(exc)
            self.done.wait(.10)
