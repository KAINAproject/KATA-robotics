"""D435 scene localization and cup/hand segmentation for all three UMI camera views."""
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from hashlib import sha256
from pathlib import Path
import time
from zipfile import ZipFile
import zlib

import cv2
import numpy as np
from policies.reference_replay.live import LiveCameras
from policies.reference_replay.pick_place_vision import localize_cup, localize_depth_kettle
from . import taught
from .d435_sam3 import Sam3CupMask
from .qwen_detection import depth_images_in_box, recover_d435, region_trace
from .scene import D435SessionChanged, capture_cup, capture_d435_frame
from .live_tool_observations import LiveToolObservations
from .grasp_geometry import DEPTH_LANDMARKS, FIXED_BOWL_SOURCES, GRASP_NAMES, grasp_window
from .utensil_depth import localize_caddy, localize_held_whisk, localize_utensil
from .kensui_observation import observe_kensui
from .grasp_observation import GraspMasks
from .cup_grasp_mask import cup_masks
from .operator_observation import camera_mount, detection_view, display_surface, publish, publish_cup_mask, publish_grasp, record_view
from policies.reference_replay.cupmovev3_umi_contract import CAMERAS
from training.wrist_dp.cache_cupmovev3_umi_servo import CupMasks
from .detection import NoTarget, ObservationUnavailable, find_target
from .modules import MODE, log_recognition, profile_path, read, serve, step_dir, watching, write
from .observations import live_cup_history, recorded_cup_history

ASSETS = Path("/reference")


def qwen_progress(job, target, subject=None):
    return partial(log_recognition, job, target, "recheck", subject=subject or GRASP_NAMES.get(target, "茶碗"))


class Perception:
    name = "perception"

    def __init__(self):
        self.masks = CupMasks()
        self.gpu_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cup-masks")
        self.cache = OrderedDict()
        root = self.masks.assets
        manifest = read(root / "refinement.json")
        self.identity = {k:sha256((root / path).read_bytes()).hexdigest() for k, path in
                         (("detector_sha256","cup_hand/weights/best.pt"), ("camera_sha256","camera.json"))}
        if any(manifest[k] != v for k, v in self.identity.items()):
            raise ValueError("Detector or wrist calibration differs from deployment")
        self.grasps = GraspMasks(self.masks.detector, self.identity)
        # Load the detector on its serving thread before starting the live observation clock.
        warmup = (root / "warmup.jpg").read_bytes()
        self.gpu_worker.submit(self.masks.detector.one, warmup, 0).result()
        # A new cup history can require two uncached masks in the first control tick.
        self.gpu_worker.submit(cup_masks, self.masks.detector, [warmup, warmup], 0).result()

        self.sam3_cup = None
        self.bowl_geometry = self.bowl_mount = None
        if MODE == "live":
            self.bowl_geometry = read(Path("/kata/library/cup-grasp-d435.json"))
            taught.checked(ASSETS / self.bowl_geometry["reference"]["robot_camera_prior"], self.bowl_geometry["mount_sha256"])
            self.bowl_mount = camera_mount(self.bowl_geometry, ASSETS)
        self.tool_observations = LiveToolObservations() if MODE == "live" else None

    def mask_frame(self, images, sources):
        key = tuple((meta["session_id"], meta["sequence"], meta["monotonic_ns"], sha256(image).digest())
                    for meta, image in zip(sources, images, strict=True))
        masks = self.gpu_worker.submit(self.packed_masks, key, images).result()
        return {name:dict(meta, mask_b64=mask) for name, meta, mask in zip(CAMERAS, sources, masks, strict=True)}

    def packed_masks(self, key, images):
        if key not in self.cache:
            packed, _ = self.masks.process([images])
            self.cache[key] = [base64.b64encode(zlib.compress(plane.tobytes(), 1)).decode() for plane in packed[0]]
        self.cache.move_to_end(key)
        while len(self.cache) > 8:
            self.cache.popitem(last=False)
        return self.cache[key]

    def close(self):
        if self.tool_observations:
            self.tool_observations.close()
        self.gpu_worker.shutdown()

    def mask_observation(self, observation):
        history = []
        for row in observation["history"]:
            metas = [dict(row["cameras"][name]) for name in CAMERAS]
            images = [base64.b64decode(meta.pop("jpeg_b64"), validate=True) for meta in metas]
            history.append(dict(row, cameras=self.mask_frame(images, metas)))
        return {"history":history, **self.identity}

    def segment_d435_cup(self, frame):
        def detect():
            if self.sam3_cup is None:
                bundle = ASSETS / "d435-sam3"
                taught.checked(bundle / "sam3.pt", self.bowl_geometry["sam3_sha256"])
                self.sam3_cup = Sam3CupMask(bundle)
            return self.sam3_cup.detect(frame)
        return self.gpu_worker.submit(detect).result()

    def grasp_bowl_centers(self, config, side, frames):
        if config["ee_frame"] != self.bowl_geometry["ee_frame"]:
            raise ValueError("D435 bowl and grasp palm use different root frames")
        centers = []
        for frame in frames:
            cal = frame["calibration"]
            if (frame.get("depth_z16") is None or len(frame["depth_z16"]) == 0 or cal.get("recorded_depth_alignment") != "color"
                    or cal.get("point_cloud_frame", "d435_color_optical_frame") != "d435_color_optical_frame"):
                raise ObservationUnavailable("D435のカラーに整列した深度がありません")
            mask, _ = self.segment_d435_cup(frame)
            try:
                poses, _ = localize_cup(frame, self.bowl_mount, self.bowl_geometry["planning"],
                                        handover=side == "left", cup_mask=mask)
            except ValueError as exc:
                if str(exc).startswith(("D435: insufficient tabletop depth", "天板平面")):
                    raise NoTarget(str(exc)) from exc
                raise
            centers.append(poses["right_cup" if side == "right" else "handover_cup"][:3, 3].tolist())
        return centers

    @staticmethod
    def fixed_bowl(job, frame, anchors, side, coordinate_frame, source, quality):
        key = "right_cup" if side == "right" else "handover_cup"
        shot = dict(source=source, camera="d435", frame=coordinate_frame, side=side, run_id=job["run_id"],
                    target="bowl", landmark="bowl_center", xyz_m=anchors[key][:3, 3].tolist(), quality=quality,
                    **{k: frame[k] for k in ("monotonic_ns", "timestamp_ns", "sequence", "session_id")})
        return publish_grasp(job, "bowl", shot)

    def continuous_grasp(self, job, config, name, stop, *, reference=None, planning=None):
        if self.tool_observations is None:
            return None
        result = self.tool_observations.measurement(name, config, job["args"].get("after_ns", 0), stop)
        if result is None:
            return None
        frame, (center, quality) = result
        target, side, landmark = taught.tool_identity(name)
        if name == "kettle" and reference is not None:
            # Apply the same support-level check as localize_depth_kettle.
            if abs(center[2] - reference[2]) > planning["body_radii_m"][2]:
                return None
            quality.update(reference_body_center_m=list(reference), shift_from_recording_m=(center-reference).tolist())
        shot = dict(frame, target=target, landmark=landmark, source="fixed_depth", camera="d435",
                    frame=config["ee_frame"], side=side, run_id=job["run_id"], xyz_m=center.tolist(), quality=quality)
        if reference is not None:
            shot = taught.with_recorded_height(config, name, shot, reference)
        return publish_grasp(job, target, shot)

    def grasp_bowl(self, job, stop, *, search=None):
        config = taught.grasp_profile(read(profile_path(job)), job["mode"])
        spec = config["grasps"][job["args"]["target"]]
        source = spec.get("bowl_position_source")
        if (job["mode"] != "live" or source not in FIXED_BOWL_SOURCES
                or config["ee_frame"] != self.bowl_geometry["ee_frame"]):
            raise ValueError("A fixed D435 bowl measurement requires the matching live grasp profile")
        side = spec["side"]
        allow_contents = job["args"].get("allow_contents", False)
        if allow_contents and (side != "left" or source != "fixed_depth"):
            raise ValueError("An occupied bowl requires the center-table RGB-D observation")
        if source == "fixed_depth" and not allow_contents:
            shot = self.continuous_grasp(job, config, job["args"]["target"], stop)
            if shot is not None:
                return shot
        settings = {k:config["cameras"][k] for k in ("d435", "max_age_ms", "wait_seconds")}
        attempts = config.get("detection_attempts", 1) if allow_contents or search else 1
        with closing(LiveCameras(settings)) as cam:
            frame, (anchors, quality) = capture_cup(
                dict(self.bowl_geometry, detection_attempts=attempts), cam, self.bowl_mount,
                stop, max(job["args"].get("after_ns", 0), time.monotonic_ns()), handover=side == "left",
                depth_only=source == "fixed_depth" and not allow_contents,
                on_surface=partial(display_surface, "tea_bowl"),
                segment_cup=self.segment_d435_cup if source == "fixed_sam3" else None,
                qwen=True, allow_contents=allow_contents, search=search, progress=qwen_progress(job, "bowl"),
                trace=region_trace(job, search.subject if search else "把持前の茶碗"),
                placement=config.get("chasen_placement") if allow_contents else None,
                measure_rim=allow_contents and taught.needs_bowl_rim(config))
        return self.fixed_bowl(job, frame, anchors, quality.get("observed_side", side), config["ee_frame"], source, quality)

    def held_whisk(self, job, stop):
        config = read(profile_path(job))
        palm = np.asarray(job["args"]["held_near_xyz_m"], dtype=float)
        if (job["mode"] != "live" or job["args"]["target"] != "chasen"
                or config["ee_frame"] != self.bowl_geometry["ee_frame"]
                or palm.shape != (3,) or not np.isfinite(palm).all()):
            raise ValueError("A held whisk observation needs the measured right palm in the robot frame")
        settings = {k:config["cameras"][k] for k in ("d435", "max_age_ms", "wait_seconds")}
        with closing(LiveCameras(settings)) as camera:
            capture = partial(capture_d435_frame, camera, stop)

            def acquire(cutoff):
                frame = capture(cutoff, depth_only=False)
                return frame["monotonic_ns"], frame

            def locate(frame, box=None):
                plastic = config.get("chasen_placement", {}).get("material") == "plastic"
                return localize_held_whisk(frame, self.bowl_mount, self.bowl_geometry["planning"], palm, box=box,
                                           plastic=plastic)

            recover = partial(recover_d435, capture, target="chasen", localize=locate, stop=stop, depth_only=False,
                              progress=qwen_progress(job, "chasen", "保持中の茶筅"), trace=region_trace(job, "保持中の茶筅"))
            frame, (xyz, quality) = find_target("D435・保持中の茶筅", config["detection_attempts"],
                                               time.monotonic_ns(), stop, acquire, locate, recover=recover)
        return dict(target="chasen", landmark="whisk_body", source="held_rgbd", camera="d435", frame=config["ee_frame"],
                    side="right", run_id=job["run_id"], xyz_m=xyz.tolist(), quality=quality,
                    **{k: frame[k] for k in ("monotonic_ns", "timestamp_ns", "sequence", "session_id")})

    def grasp_object_depth(self, job, stop, *, search=None):
        config = taught.grasp_profile(read(profile_path(job)), job["mode"])
        name = job["args"]["target"]
        kettle = name == "kettle" if search else job["operation"] in {"grasp-kettle-depth","kettle-cloud"}
        if name not in (("kettle",) if kettle else ("chakin", "chasen")):
            raise ValueError("Unexpected grasp depth target")
        spec = config["grasps"][name]
        reference = None
        if kettle and (config.get("measured_grasps_sha256") or name in config.get("recorded_height_targets", ())):
            reference = grasp_window(config, name, taught.ROOT)["reference_object_xyz_m"]
        filename = "kettle-grasp-d435.json" if kettle else "utensil-grasp-d435.json"
        geometry = read(taught.checked(Path("/kata/library") / filename, spec["depth_geometry_sha256"]))
        taught.checked(ASSETS / geometry["reference"]["robot_camera_prior"], geometry["mount_sha256"])
        mount = camera_mount(geometry, ASSETS)
        if (job["mode"] != "live" or spec["side"] != ("left" if kettle else "right")
                or spec.get("object_position_source") != "fixed_depth"
                or config["ee_frame"] != geometry["ee_frame"]):
            raise ValueError("Expected a matching live depth grasp profile")
        if not job["operation"].endswith("-cloud") and not job["args"].get("utensil_feedback"):
            shot = self.continuous_grasp(job, config, name, stop, reference=reference, planning=geometry["planning"])
            if shot is not None:
                return shot
        settings = {k:config["cameras"][k] for k in ("d435","max_age_ms","wait_seconds")}
        with closing(LiveCameras(settings)) as camera:
            capture = partial(capture_d435_frame, camera, stop)

            def acquire(cutoff):
                frame = capture(cutoff, depth_only=name != "chakin")
                return frame["monotonic_ns"], frame

            def locate(frame, box=None):
                planning = geometry["planning"]
                if kettle:
                    images = None if box is None else depth_images_in_box(frame, mount, planning, box)
                    return localize_depth_kettle(frame, mount, planning, on_surface=partial(display_surface, "kettle"),
                                                 images=images, reference_center=reference)
                model = "tea_cloth" if name == "chakin" else "tea_whisk"
                return localize_utensil(frame, mount, planning, name, on_surface=partial(display_surface, model),
                                        image_box=box)

            if job["operation"] in {"chasen-cloud","kettle-cloud","chakin-cloud"}:
                return self.object_cloud(job, config, name, spec["side"], capture, locate, mount, stop)
            attempts = config.get("detection_attempts", 1)
            recover = partial(recover_d435, capture, target=name, localize=locate, stop=stop, depth_only=name != "chakin",
                              progress=search.log if search else qwen_progress(job, name),
                              trace=region_trace(job, search.subject if search else "把持前の" + GRASP_NAMES[name]),
                              initial_region=search.initial_region if search else None)
            cutoff = max(time.monotonic_ns(), job["args"].get("after_ns", 0))
            if job["args"].get("utensil_feedback") and name in config.get("utensil_feedback", {}).get("targets", ()):
                from .utensil_depth import feedback_burst
                frame, (xyz, quality) = feedback_burst(name, cutoff, stop, acquire, locate,
                                                        config["utensil_feedback"])
            else:
                frame, (xyz, quality) = find_target("D435深度・" + GRASP_NAMES[name], attempts, cutoff, stop,
                                                acquire, locate, recover=recover, on_miss=search.miss if search else None,
                                                on_exhausted=search.exhausted if search else None)
        shot = dict(target=name, landmark=DEPTH_LANDMARKS[name], source="fixed_depth", camera="d435", frame=config["ee_frame"], side=spec["side"],
                    run_id=job["run_id"], xyz_m=xyz.tolist(), quality=quality,
                    **{k: frame[k] for k in ("monotonic_ns","timestamp_ns","sequence","session_id")})
        if kettle:
            shot = taught.with_recorded_height(config, name, shot, reference)
        return publish_grasp(job, name, shot)

    @staticmethod
    def object_cloud(job, config, name, side, capture, locate, mount, stop):
        from .chasen_dp3 import sphere
        args = job["args"]
        if job["operation"] != name+"-cloud" or not config.get(name.replace("-", "_")+"_dp3"):
            raise ValueError("Missing object DP3 profile")
        cutoff = max(time.monotonic_ns(), args["after_ns"])
        if "center" in args:
            frame = capture(cutoff, depth_only=True, session=args.get("session_id"))
            xyz = np.asarray(args["center"])
        else:
            def acquire(after):
                frame = capture(after, depth_only=name not in ("chakin", "caddy"), session=args.get("session_id"))
                return frame["monotonic_ns"], frame

            frame, (xyz, quality) = find_target("D435・" + GRASP_NAMES[name], config.get("detection_attempts", 3),
                                                cutoff, stop, acquire, locate)
        info = {k: frame[k] for k in ("monotonic_ns","timestamp_ns","sequence","session_id")}
        if "center" not in args:
            info.update(target=name, landmark=DEPTH_LANDMARKS[name], source="fixed_depth",
                        camera="d435", frame=config["ee_frame"], side=side, run_id=job["run_id"],
                        xyz_m=xyz.tolist(), quality=quality)
            publish_grasp(job, name, info)
        # The first kettle crop is around the body, including the entire handle.
        # Subsequent crops are already centered on the handle crown.
        initial = args.get("initial_cloud", False) or "center" not in args
        pts = sphere(frame, mount, xyz, .24 if name == "kettle" and initial else .1)
        return dict(info, points=base64.b64encode(pts.astype("<f4").tobytes()).decode())

    def grasp_caddy(self, job, stop, *, search=None):
        config = read(profile_path(job))
        rule = taught.caddy_reference(config)
        tray_size = None
        if config.get("caddy_arm_reference", {}).get("tray_centerline"):
            tray_size = read(Path("/kata/library/operator-tools/catalog.json"))["round_tray"]["size_m"]
        if job["mode"] != "live" or config["ee_frame"] != self.bowl_geometry["ee_frame"]:
            raise ValueError("Caddy localization requires live D435 in the teaching frame")
        if job.get("operation") != "caddy-cloud":
            shot = self.continuous_grasp(job, config, "caddy", stop, reference=rule["lid_xyz_m"])
            if shot is not None:
                return shot
        templates = []
        for view in rule["templates"]:
            path = taught.checked(taught.caddy_asset(view["file"]), view["sha256"])
            templates.append(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
        settings = {k:config["cameras"][k] for k in ("d435", "max_age_ms", "wait_seconds")}
        with closing(LiveCameras(settings)) as camera:
            capture = partial(capture_d435_frame, camera, stop)
            def acquire(cutoff):
                frame = capture(cutoff, depth_only=False)
                return frame["monotonic_ns"], frame

            cutoff = max(time.monotonic_ns(), job["args"]["after_ns"])
            def locate(frame, box=None):
                return localize_caddy(frame, self.bowl_mount, self.bowl_geometry["planning"], rule, templates,
                                      box=box, tray_size=tray_size, on_surface=partial(display_surface, "tea_caddy"))
            if job.get("operation") == "caddy-cloud":
                return self.object_cloud(job, config, "caddy", "right", capture, locate, self.bowl_mount, stop)
            recover = partial(recover_d435, capture, target="caddy", localize=locate, stop=stop,
                              depth_only=False, progress=search.log, initial_region=search.initial_region,
                              trace=region_trace(job, search.subject)) if search else None
            frame, (xyz, quality) = find_target("D435・棗", config["detection_attempts"], cutoff, stop, acquire, locate,
                                                recover=recover, on_miss=search.miss if search else None,
                                                on_exhausted=search.exhausted if search else None)
        (step_dir(job) / f"caddy-d435-{frame['sequence']}.jpg").write_bytes(frame["color"])
        shot = dict(target="caddy", landmark=DEPTH_LANDMARKS["caddy"], source="fixed_depth", camera="d435",
                    frame=config["ee_frame"], side="right", run_id=job["run_id"], xyz_m=xyz.tolist(), quality=quality,
                    **{k: frame[k] for k in ("monotonic_ns", "timestamp_ns", "sequence", "session_id")})
        return publish_grasp(job, "caddy", taught.with_recorded_height(config, "caddy", shot, rule["lid_xyz_m"]))

    def scene(self, job, stop):
        config = read(profile_path(job))
        op = job["operation"]
        region = job["args"].get("region", "right")
        if op not in {"observe","verify"} or region not in {"right","handover"}:
            raise ValueError("Unknown scene operation")
        handover = region == "handover"
        phase = "handover" if handover else ("verified" if op == "verify" else "initial")
        view = {}
        previous = None
        if handover or op == "verify":
            previous = job["inputs"]["initial"]
            if previous["coordinate_frame"] != config["ee_frame"]:
                raise ValueError("Observations use different coordinate frames")
        if MODE == "live" and op == "verify" and job["args"].get("reuse_initial"):
            anchor = previous.get("fixed_bowl", {})
            source = taught.grasp_profile(config, "live")["grasps"]["right-cup"].get("bowl_position_source")
            if (source not in FIXED_BOWL_SOURCES or anchor.get("source") != source
                    or anchor.get("run_id") != job["run_id"] or anchor.get("side") != "right"):
                raise ObservationUnavailable("今回の開始時にD435で観測した茶碗位置がありません")
            frame = previous["frame"]
            view = publish(job, phase, dict(frame=config["ee_frame"], camera="D435", timestamp_ns=str(frame["timestamp_ns"]),
                                           sequence=str(frame["sequence"]), session=str(frame["session_id"]),
                                           objects=previous["observation"]["objects"]))
            scene = dict(previous, observation=view, reused_initial=True)
            write(step_dir(job) / "scene.json", scene)
            return dict(service=self.name, region=region, observed_ns=frame["monotonic_ns"], outputs={phase:scene})
        after = time.monotonic_ns()
        if handover:
            after = job["inputs"]["boundary_receipt"]["sent_ns"]
        if MODE == "recorded":
            ref = read(ASSETS / Path(config["reference"]["bundle"]).name)
            anchors = {k:np.array(v) for k,v in ref["anchors"].items()}
            anchors["right_cup"][:3,3] += [.015,-.010,0.]
            anchors["handover_cup"][:3,3] += [-.015,.010,0.]
            stamp = max(after + 1, time.monotonic_ns())
            frame = dict(timestamp_ns=ref["handover_timestamp_ns" if handover else "reference_timestamp_ns"],
                         monotonic_ns=stamp, session_id="bundled-reference", sequence=job["step"])
            quality = {"source":"bundled_smoke_anchors"}
            def recorded_view():
                packet = read(ASSETS / "operator-scenes" / ("handover.json" if handover else "initial.json"))
                if (packet["source_mcap_sha256"] != ref["reference_episode"]["source_mcap_sha256"]
                        or packet["timestamp_ns"] != str(frame["timestamp_ns"]) or packet["frame"] != config["ee_frame"]):
                    raise ValueError("表示用点群の参照エピソードまたは時刻が一致しません")
                packet.pop("cloud", None)
                for obj in packet["objects"]:
                    obj["planning_position_m"] = anchors[obj["id"]][:3,3].tolist()
                return packet
            view = record_view(job, phase, frame, recorded_view)
        else:
            publish(job, phase, {"objects":[]})
            mount = camera_mount(config, ASSETS)
            detector = job["args"].get("cup_detector", "rgbd")
            if detector not in FIXED_BOWL_SOURCES and detector not in ("rgbd", "sam3"):
                raise ValueError("Unknown D435 cup detector")
            segment_cup = self.segment_d435_cup if detector in ("sam3", "fixed_sam3") else None
            if detector in FIXED_BOWL_SOURCES:
                config = dict(config, detection_attempts=1)
            def store_observation(frame, result):
                nonlocal view
                view = record_view(job, phase, frame, lambda: detection_view(frame, config["ee_frame"], result, handover))
            d435_settings = {key: config["cameras"][key] for key in ("d435", "max_age_ms", "wait_seconds")}
            with closing(LiveCameras(d435_settings)) as cam:
                capture, (anchors, quality) = capture_cup(config, cam, mount, stop, after, handover=handover,
                                                         session=previous["frame"]["session_id"] if previous else None,
                                                         on_observation=store_observation, segment_cup=segment_cup,
                                                         depth_only=detector == "fixed_depth",
                                                         on_surface=partial(display_surface, "tea_bowl"),
                                                         on_mask=lambda frame, pixels: publish_cup_mask(job, frame, pixels),
                                                         qwen=True, progress=qwen_progress(job, "bowl"),
                                                         trace=region_trace(job, "受け渡し位置の茶碗" if handover else "右手側の茶碗"))
            frame = {k:capture[k] for k in ("timestamp_ns","monotonic_ns","sequence","session_id")}
        if previous:
            from scipy.spatial.transform import Rotation
            for key in (("table",) if handover else ("table","right_cup")):
                old, new = np.array(previous["anchors"][key]), anchors[key]
                if (np.linalg.norm(new[:3,3] - old[:3,3]) > .025
                        or Rotation.from_matrix(old[:3,:3].T @ new[:3,:3]).magnitude() > np.deg2rad(8)):
                    raise ValueError(f"計画後にアンカーが移動しました（{key}）")
        dest = step_dir(job)
        dest.mkdir(exist_ok=True)
        scene = dict(frame=frame, coordinate_frame=config["ee_frame"], quality=quality, observation=view,
                     anchors={k:v.tolist() for k,v in anchors.items()})
        if MODE == "live" and detector in FIXED_BOWL_SOURCES:
            scene["fixed_bowl"] = self.fixed_bowl(job, frame, anchors, "left" if handover else "right", config["ee_frame"], detector, quality)
        write(dest / "scene.json", scene)
        return dict(service=self.name, region=region, observed_ns=frame["monotonic_ns"], outputs={phase:scene})

    def recorded_wrist(self, job):
        args = job["args"]
        name = args["bundle"]
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Invalid wrist bundle")
        bundle = ASSETS / name
        case, = [c for c in read(bundle / "recorded_check.json") if c["context"]["side"] == args["side"]]
        with ZipFile(bundle / "recorded_rgb.zip") as images:
            if "target" in args:
                config = read(profile_path(job))
                target, side = args["target"], args["side"]
                spec = config["grasps"][target]
                hand = ("right", "left").index(side)
                if spec["side"] != side or spec.get("scene_camera"):
                    raise ValueError("Recorded grasp requires the matching wrist-only checkpoint")
                history = case["observation"]["history"]
                cameras = [row["cameras"]["wrist_" + side] for row in history]
                stamps = [camera["monotonic_ns"] for camera in cameras]
                if any(abs(t - row["joint_monotonic_ns"]) > 50_000_000 for t, row in zip(stamps, history)):
                    raise ValueError("Recorded palm and wrist timestamps differ by more than 50 ms")
                palms = [row["palms"][hand] for row in history]
                pair = [(t, images.read(camera["asset"]), palm) for t, camera, palm in zip(stamps, cameras, palms)]
                self.gpu_worker.submit(self.grasps.prepare, config, target).result()
                visible, masks = self.gpu_worker.submit(self.grasps.segment, config, target, pair, bundle.name).result()
                return dict(target=target, side=side, stamps=stamps, masks=masks, palms=palms,
                            mask_sha256=spec["mask_sha256"], target_visible=visible)
            for row in case["observation"]["history"]:
                for camera in row["cameras"].values():
                    camera["jpeg_b64"] = base64.b64encode(images.read(camera.pop("asset"))).decode()
        return dict(observation=self.mask_observation(case["observation"]), expected=case["expected_action"])

    def cup_history(self, job, stop):
        config, args = read(profile_path(job)), job["args"]
        name, frame = args["target"], args["frame"]
        spec = config["grasps"][name]
        if spec["policy"] != "cup_pick" or not spec["start_frame"] <= frame < spec["end_frame"]:
            raise ValueError("Observation outside cup grasp")
        side = spec["side"]

        def acquire(after):
            if job["mode"] == "recorded":
                pair = recorded_cup_history(config, name, frame, after+1)
            else:
                pair = live_cup_history(config, side, job, stop, after+1)
            return pair[-1].monotonic_ns, pair

        def visible(pair):
            capture = pair[-1].cameras[0]
            planes = self.gpu_worker.submit(self.masks.detector.one, capture.jpeg, ("right","left").index(side)).result()
            if not planes[0].any():
                raise NoTarget(name)

        pair, _ = find_target("茶碗（把持側の手首）", config["detection_attempts"], args["after_ns"],
                              stop, acquire, visible)
        # The checkpoint always consumes left, then right, regardless of the wrist chosen as the clock.
        model_order = (0,1) if side == "left" else (1,0)
        return dict(target=name, side=side, observed_ns=pair[-1].monotonic_ns,
                    stamps=[s.monotonic_ns for s in pair], joints=[s.joints.tolist() for s in pair],
                    images=[[base64.b64encode(s.cameras[i].jpeg).decode() for i in model_order] for s in pair])

    def motion_snapshot(self, job):
        from .observations import recent_wrist_frames
        directory = step_dir(job)
        directory.mkdir(exist_ok=True)
        if (directory/"motion-frames.json").is_file():
            return {"saved": True}
        cutoff = int(job["args"]["failure_ns"])
        frames = []
        if self.grasps.recent_key == (job["run_id"], job["step"]):
            frames = [(stamp,jpeg,q,hand,True) for stamp,jpeg,q,hand in self.grasps.recent_frames
                      if job["mode"] == "recorded" or 0 <= cutoff-stamp <= 3_000_000_000]
        if not frames and job["mode"] == "live":
            cameras = read(profile_path(job))["cameras"]
            for side in ("right","left"):
                try:
                    found = recent_wrist_frames(cameras,side,cutoff-500_000_000,limit=16)
                except (ValueError, OSError):
                    continue
                matched = sorted((int(m["monotonic_ns"]),j) for m,j in found if m["monotonic_ns"] <= cutoff)
                for i in sorted({0,len(matched)-1}) if matched else ():
                    frames.append((*matched[i],None,side,False))
        if job["mode"] == "live":
            from .d435_view import latest_rgbd_slot
            cameras = read(profile_path(job))["cameras"]
            try:
                with latest_rgbd_slot(Path("/dev/shm")/cameras["d435"], nonblocking=True) as slot:
                    if not slot.calibration.get("kata_replay") and abs(slot.mono-cutoff) <= cameras["max_age_ms"]*1e6:
                        frames.append((slot.mono,slot.jpeg(),None,"front",False))
            except (OSError, ValueError, RuntimeError, KeyError):
                pass
        meta = []
        for i,(stamp,jpeg,q,side,grasp) in enumerate(frames):
            (directory/f"motion-{i}.jpg").write_bytes(bytes(jpeg))
            meta.append(dict(stamp_ns=str(stamp), measured=None if q is None else q.tolist(), side=side, grasp=grasp))
        write(directory/"motion-frames.json", meta)
        return {"count":len(meta)}

    def handle(self, route, job):
        if route == "current-d435":
            from .d435_view import latest_rgbd_slot
            cameras = read(profile_path(job))["cameras"]
            with latest_rgbd_slot(Path("/dev/shm") / cameras["d435"], nonblocking=True) as slot:
                if (job["mode"] != "live" or slot.calibration.get("kata_replay")
                        or not 0 <= time.monotonic_ns() - slot.mono <= cameras["max_age_ms"] * 1e6):
                    raise ObservationUnavailable("現在の実機D435画像を取得できません")
                return dict(stamp_ns=slot.mono, jpeg=base64.b64encode(slot.jpeg()).decode())
        if route == "recovery-views":
            from .d435_view import latest_rgbd_slot
            from .observations import recent_wrist_frames, SPAN_NS
            cameras = read(profile_path(job))["cameras"]
            side = job["args"]["side"]
            if job["mode"] != "live" or side not in ("left", "right"):
                raise ObservationUnavailable("実機の把持側カメラを指定してください")
            after = job["args"].get("after_ns", 0)
            deadline = time.monotonic() + 1.
            while True:
                with latest_rgbd_slot(Path("/dev/shm") / cameras["d435"], nonblocking=True) as slot:
                    stamp = slot.mono
                    if slot.calibration.get("kata_replay") or not 0 <= time.monotonic_ns()-stamp <= cameras["max_age_ms"]*1e6:
                        raise ObservationUnavailable("新しいD435画像がありません")
                    front = slot.jpeg()
                wrists = recent_wrist_frames(cameras, side, max(after+1, stamp-SPAN_NS))
                if stamp > after and wrists:
                    break
                if time.monotonic() >= deadline:
                    raise ObservationUnavailable("補正後の両カメラの画像がありません")
                time.sleep(.02)
            if not wrists:
                raise ObservationUnavailable("同時刻の手首画像がありません")
            meta, wrist = min(wrists, key=lambda item: abs(item[0]["monotonic_ns"]-stamp))
            if abs(meta["monotonic_ns"]-stamp) > SPAN_NS:
                raise ObservationUnavailable("手首とD435の観測時刻が一致しません")
            return dict(images=[base64.b64encode(jpeg).decode() for jpeg in (wrist, front)],
                        wrist_ns=meta["monotonic_ns"], front_ns=stamp)
        if route == "motion-snapshot":
            return self.motion_snapshot(job)
        if route == "masks":
            return self.mask_observation(job["args"]["observation"])
        if route == "recorded-wrist":
            return self.recorded_wrist(job)
        with watching(job) as stop:
            if route == "inspect-motion-tools":
                from .tool_recognition import observe_startup_target
                name = job["args"]["target"]
                key = taught.tool_identity(name)[0]
                reasons = {}
                shot = observe_startup_target(self, job, stop, name, key, 0, {}, reasons)
                return dict(observation=shot, reason=reasons.get(key))
            if route == "initial-tools":
                from .tool_recognition import observe_initial_tools
                return observe_initial_tools(self, job, stop)
            if job["args"].get("scene_recheck") and route in {
                    "grasp-bowl", "grasp-utensil-depth", "grasp-kettle-depth", "grasp-caddy-depth"}:
                from .tool_recognition import observe_one
                name = "caddy" if route == "grasp-caddy-depth" else job["args"]["target"]
                return observe_one(self, job, stop, name)
            if route in {"pickup-depth", "pickup-wrist"}:
                from .pickup_observation import observe
                return observe(self, route, job, stop)
            if route == "record-teaching":
                from .teaching_capture import record
                return record(job, stop)
            if route in {"observe", "verify"}:
                return self.scene(job, stop)
            if route == "grasp-history":
                return self.grasps.history(read(profile_path(job)), job, stop, self.gpu_worker,
                                           locate_bowl=self.grasp_bowl_centers)
            if route in {"right-cup-cloud", "left-cup-cloud"}:
                name = route.removesuffix("-cloud")
                config = read(profile_path(job))
                if "center" not in job["args"] or job["args"]["target"] != name:
                    raise ValueError("Missing fixed bowl center")
                settings = {k: config["cameras"][k] for k in ("d435", "max_age_ms", "wait_seconds")}
                with closing(LiveCameras(settings)) as cam:
                    capture = partial(capture_d435_frame, cam, stop)
                    try:
                        return self.object_cloud(job, config, name, name.split("-")[0], capture, None, self.bowl_mount, stop)
                    except D435SessionChanged as exc:
                        # Preserve the observation error across the skill boundary.
                        raise ObservationUnavailable(str(exc)) from exc
            if route == "grasp-bowl":
                return self.grasp_bowl(job, stop)
            if route in {"initial-kensui", "grasp-kensui-depth"}:
                return observe_kensui(job, stop, self.bowl_mount, self.bowl_geometry, initial=route == "initial-kensui",
                                      observations=self.tool_observations)
            if route in {"grasp-caddy-depth","caddy-cloud"}:
                return self.grasp_caddy(job, stop)
            if route == "grasp-utensil-depth" and "held_near_xyz_m" in job["args"]:
                return self.held_whisk(job, stop)
            if route in {"grasp-kettle-depth", "grasp-utensil-depth", "chasen-cloud", "kettle-cloud", "chakin-cloud"}:
                return self.grasp_object_depth(job, stop)
            if route == "cup-history":
                return self.cup_history(job, stop)
        raise ValueError("Unknown perception route")


if __name__ == "__main__":
    serve(Perception())
